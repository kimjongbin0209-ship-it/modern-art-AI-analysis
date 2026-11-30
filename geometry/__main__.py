import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .study import (
    DEFAULT_SETTINGS, MODELS, PARADIGM_CONDITIONS, QWEN_IMAGE_MODEL, locked_run,
    read_artworks, read_human_archive, read_human_rules, read_paradigms, read_starters,
)


def arguments(argv=None):
    cli = argparse.ArgumentParser(description="HSS279 study generation and analysis.")
    cli.add_argument("--inputs", type=Path, default=Path("inputs"))
    cli.add_argument("--run", type=Path, default=Path("runs/study"))
    cli.add_argument("--backend", choices=("cuda", "mock"), default="cuda")
    cli.add_argument("--seed", type=int, default=279)
    cli.add_argument("--size", type=int, default=768, help="Square output size. Keep 768 for study runs.")
    cli.add_argument("--image-model", choices=("flux", "qwen-image"), default="flux")
    cli.add_argument("--steps", type=int)
    cli.add_argument("--guidance", type=float)
    cli.add_argument("--flux-placement", choices=("cuda", "model-offload", "sequential", "split-text"),
                     default="model-offload")
    cli.add_argument("--qwen-image-placement", choices=("cuda", "model-offload", "sequential", "split-text"),
                     default="model-offload")
    cli.add_argument("--denoiser-cpu-blocks", type=int, default=0,
                     help="Offload this many denoiser blocks in split-text mode.")
    cli.add_argument("--preferred-denoiser-cpu-blocks", type=int,
                     help="Use fewer CPU blocks when the GPU has enough free memory.")
    cli.add_argument("--text-encoder-cpu-blocks", type=int, default=0,
                     help="Offload this many image-prompt encoder blocks in split-text mode.")
    qwen_placement = cli.add_mutually_exclusive_group()
    qwen_placement.add_argument("--qwen-gpu-gib", type=int, default=None,
                                help="Cap Qwen placement on GPU and offload remaining weights to CPU.")
    qwen_placement.add_argument("--qwen-cpu-embeddings", action="store_true",
                                help="Keep Qwen's input embedding table on CPU and run its other layers on GPU.")
    cli.add_argument("--qwen-max-new-tokens", type=int, default=DEFAULT_SETTINGS["qwen_max_new_tokens"])
    sub = cli.add_subparsers(dest="command", required=True)
    preflight = sub.add_parser("preflight", help="Check software, GPU, storage and model access.")
    preflight.add_argument("--online", action="store_true")
    validate = sub.add_parser("validate", help="Validate research inputs before downloading weights.")
    validate.add_argument("stage", choices=("exp1", "exp2", "exp3"))
    validate.add_argument("--available", action="store_true", help="Validate the current artwork intake for exp1.")
    sub.add_parser("pilot", help="Generate eight images and eight reference edits.")
    exp1 = sub.add_parser("exp1", help="Generate the images paired with the human dataset.")
    exp1_mode = exp1.add_mutually_exclusive_group()
    exp1_mode.add_argument("--available", action="store_true", help="Generate pairs for verified artworks collected so far.")
    exp1_mode.add_argument("--text-plan", type=Path, help="Render a verified batch from its exported briefs alone.")
    exp2 = sub.add_parser("exp2", help="Produce manifestos and paired images.")
    exp2.add_argument("--condition", choices=PARADIGM_CONDITIONS, action="append")
    exp2_mode = exp2.add_mutually_exclusive_group()
    exp2_mode.add_argument("--manifestos-from", type=Path, help="Reuse the exact published proposals from another run.")
    exp2_mode.add_argument("--manifestos-only", action="store_true", help="Prepare and checkpoint the shared proposals.")
    exp2.add_argument("--max-new-images", type=int, help="Checkpoint after rendering up to this many new images.")
    exp3 = sub.add_parser("exp3", help="Run the three edit conditions on eight artworks.")
    exp3.add_argument("--through-generation", type=int, choices=range(1, 9), default=8)
    exp3.add_argument("--max-new-images", type=int, help="Checkpoint after up to this many new edits.")
    starter = sub.add_parser("embed-starters", help="Import and embed the eight generation-zero artworks.")
    starter.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    starter.add_argument("--batch-size", type=int, default=8)
    analysis = sub.add_parser("analyze", help="Calculate metrics and exhibition projections.")
    analysis.add_argument("stage", choices=("pilot", "exp1", "exp2", "exp3"))
    analysis.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    analysis.add_argument("--batch-size", type=int, default=8)
    analysis.add_argument("--splits", type=int, default=200)
    analysis.add_argument("--available", action="store_true", help="Analyze the completed exp1 pairs only.")
    sub.add_parser("review", help="Export the anonymized evaluation packets and score sheet.")
    ratings = sub.add_parser("ratings", help="Aggregate completed blind-review CSV files.")
    ratings.add_argument("scores", type=Path, nargs="+")
    sub.add_parser("exhibit", help="Build the local Three.js installation from available results.")
    return cli, cli.parse_args(argv)


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def preflight_report(online):
    software = {name: version(name) for name in (
        "torch", "diffusers", "transformers", "accelerate", "numpy", "Pillow", "umap-learn",
    )}
    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    cache = Path(os.environ.get("HF_HUB_CACHE") or hf_home / "hub").expanduser().resolve()
    existing = next(path for path in (cache, *cache.parents) if path.exists())
    gpu = {}
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = {
                "name": torch.cuda.get_device_name(), "cuda_runtime": torch.version.cuda,
                "bf16": torch.cuda.is_bf16_supported(), "free_mib": free // 2**20, "total_mib": total // 2**20,
            }
    except (ImportError, RuntimeError, OSError) as error:
        gpu = {"error": str(error)}
    report = {
        "python": sys.version.split()[0], "software": software, "gpu": gpu,
        "hf_cache": str(cache), "hf_cache_free_gib": round(shutil.disk_usage(existing).free / 2**30, 2),
        "weight_revisions": {**MODELS, "qwen-image": QWEN_IMAGE_MODEL},
    }
    if online:
        token_file = Path(os.environ.get("HF_TOKEN_PATH") or hf_home / "token")
        token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.is_file() else "")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        access = {}
        for name, spec in report["weight_revisions"].items():
            filename = "model_index.json" if name in ("flux", "qwen-image") else "config.json"
            url = f"https://huggingface.co/{spec['id']}/resolve/{spec['revision']}/{filename}"
            try:
                with urlopen(Request(url, headers=headers, method="HEAD"), timeout=15) as response:
                    access[name] = response.status
            except HTTPError as error:
                access[name] = error.code
            except URLError:
                access[name] = "unreachable"
        report["hf_access"] = access
    print(json.dumps(report, indent=2))
    return 0 if gpu.get("bf16") and all(v == 200 for v in report.get("hf_access", {}).values()) else 1


def settings_from(args):
    qwen_image = args.image_model == "qwen-image"
    steps = args.steps if args.steps is not None else (40 if qwen_image else DEFAULT_SETTINGS["steps"])
    guidance = args.guidance if args.guidance is not None else (1.0 if qwen_image else DEFAULT_SETTINGS["guidance"])
    if args.size < 32 or args.size % 16 or steps <= 0 or guidance < 0:
        raise ValueError("Size must be a multiple of 16 and >=32. Steps must be positive, guidance nonnegative.")
    if args.qwen_gpu_gib is not None and args.qwen_gpu_gib <= 0:
        raise ValueError("--qwen-gpu-gib must be positive.")
    if args.qwen_max_new_tokens <= 0:
        raise ValueError("--qwen-max-new-tokens must be positive.")
    placement = args.qwen_image_placement if qwen_image else args.flux_placement
    if placement == "split-text" and args.command not in ("exp1", "exp2", "exp3"):
        raise ValueError("Split-text placement is available for experiments 1, 2 and 3.")
    cpu_blocks = (args.denoiser_cpu_blocks, args.text_encoder_cpu_blocks)
    if min(cpu_blocks) < 0 or (any(cpu_blocks) and placement != "split-text"):
        raise ValueError("CPU block counts must be nonnegative and require split-text placement.")
    preferred = args.preferred_denoiser_cpu_blocks
    if preferred is not None and not 0 < preferred < args.denoiser_cpu_blocks:
        raise ValueError("Preferred denoiser offload must be positive and below the regular block count.")
    settings = {
        **DEFAULT_SETTINGS, "backend": args.backend, "seed": args.seed, "size": args.size,
        "steps": steps, "guidance": guidance, "flux_placement": args.flux_placement,
        "qwen_gpu_gib": args.qwen_gpu_gib, "qwen_max_new_tokens": args.qwen_max_new_tokens,
        "inference_software": {
            name: version(name) for name in ("torch", "transformers", "diffusers", "accelerate", "Pillow")
        },
    }
    if args.qwen_cpu_embeddings:
        settings["qwen_cpu_embeddings"] = True
    if args.denoiser_cpu_blocks:
        settings["denoiser_cpu_blocks"] = args.denoiser_cpu_blocks
    if args.text_encoder_cpu_blocks:
        settings["text_encoder_cpu_blocks"] = args.text_encoder_cpu_blocks
    if qwen_image:
        settings.update(
            image_model=args.image_model, qwen_image_placement=args.qwen_image_placement,
            models={**MODELS, "qwen-image": QWEN_IMAGE_MODEL},
        )
    return settings


def validate(stage, inputs, *, available=False):
    if stage == "exp1":
        print(f"Experiment 1: {len(read_artworks(inputs, available=available))} verified artwork records.")
    elif stage == "exp2":
        paradigms = read_paradigms(inputs)
        print(f"Experiment 2: {len(paradigms)} initial paradigms, "
              f"{len(read_human_rules(inputs, paradigms))} historical rule annotations.")
        if (inputs / "human_archive.json").is_file():
            print(f"Verified {len(read_human_archive(inputs, paradigms))} historical artworks.")
    else:
        print(f"Experiment 3: {len(read_starters(inputs))} verified starting images and rule sets.")


def dispatch(args):
    from .analysis import (
        experiment_one_analysis, experiment_three_analysis, experiment_two_analysis,
        pilot_report, starter_report,
    )
    from .embeddings import ENCODERS
    from .experiments import experiment_one, experiment_three, experiment_two, pilot, prepare_starters

    action = args.command
    mutations = {"pilot", "exp1", "exp2", "exp3", "embed-starters"}
    settings = settings_from(args) if action in mutations else None
    batch_size = getattr(args, "batch_size", 8)
    if batch_size < 1 or getattr(args, "splits", 1) < 1:
        raise ValueError("Batch size and split count must be positive.")
    with locked_run(args.run.resolve(), settings) as run:
        if action == "analyze":
            if args.stage == "pilot":
                pilot_report(run)
                return
            analyses = {
                "exp1": experiment_one_analysis, "exp2": experiment_two_analysis,
                "exp3": experiment_three_analysis,
            }
            rows = run.records(args.stage)
            for encoder in ENCODERS:
                kwargs = {"repeats": args.splits, "available": args.available} if args.stage == "exp1" else {}
                analyses[args.stage](run, rows, encoder, args.device, batch_size, **kwargs)
        elif action == "embed-starters":
            starter_report(run, prepare_starters(run, args.inputs), args.device, batch_size)
        elif action == "review":
            from .review import export_review

            export_review(run)
        elif action == "ratings":
            from .review import aggregate_ratings

            aggregate_ratings(run, args.scores)
        elif action == "exhibit":
            from .exhibit import build_exhibit

            build_exhibit(run)
        else:
            from .models import Engine

            engine = Engine(run.settings, preferred_denoiser_cpu_blocks=args.preferred_denoiser_cpu_blocks)
            try:
                if action == "pilot":
                    pilot(run, engine)
                    pilot_report(run)
                elif action == "exp1":
                    experiment_one(run, engine, args.inputs, available=args.available, text_plan=args.text_plan)
                elif action == "exp2":
                    conditions = tuple(dict.fromkeys(args.condition)) if args.condition else PARADIGM_CONDITIONS
                    experiment_two(
                        run, engine, args.inputs, conditions,
                        manifestos_from=args.manifestos_from, manifestos_only=args.manifestos_only,
                        max_new_images=args.max_new_images,
                    )
                else:
                    experiment_three(
                        run, engine, args.inputs, through_generation=args.through_generation,
                        max_new_images=args.max_new_images,
                    )
            finally:
                engine.close()


def main(argv=None):
    cli, args = arguments(argv)
    try:
        if args.command == "preflight":
            return preflight_report(args.online)
        if args.command == "validate":
            validate(args.stage, args.inputs, available=args.available)
        else:
            dispatch(args)
    except (ValueError, OSError, KeyError) as error:
        cli.exit(1, f"geometry: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
