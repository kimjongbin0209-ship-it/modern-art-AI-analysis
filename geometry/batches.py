"""Render text-only experiment 1 batches and archive them to the workspace."""

import argparse
from collections import defaultdict, deque
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time

from .collection import STORAGE_LIMIT, directory_bytes
from .study import MODELS, QWEN_IMAGE_MODEL, Run, artwork_prompt, read_artworks, read_json, seed_for, write_json


GENERATORS = {"flux": MODELS["flux"], "qwen-image": QWEN_IMAGE_MODEL}


def ordered_works(works):
    groups = defaultdict(deque)
    for work in sorted(works, key=lambda row: ("brief_method" in row, row["id"])):
        groups[work["movement"]].append(work)
    ordered = []
    while any(groups.values()):
        ordered.extend(group.popleft() for group in groups.values() if group)
    return ordered


def completed_by_model(runs, seed=279, verify=False):
    finished = defaultdict(set)
    for directory in [runs / "exp1-flux", *sorted((runs / "exp1-batches").glob("*/"))]:
        config = directory / "run.json"
        plan = directory / "plans" / "exp1.json"
        if not config.is_file() or not plan.is_file():
            continue
        run = Run(directory, None)
        if run.settings["backend"] != "cuda" or run.seed != seed:
            continue
        model = run.settings.get("image_model", "flux")
        for row in run.records("exp1"):
            spec = row["spec"]
            if spec["kind"] == "generated" and spec["model"] == GENERATORS[model]:
                if verify:
                    run.image_hash(row)
                finished[model].add(spec["pair_id"])
    return finished


def archive_batch(ssh, remote, batch_name, destination, works, model, seed):
    directory = remote / "runs" / "exp1-batches" / batch_name
    with tempfile.TemporaryDirectory(prefix=".incoming-", dir=destination.parent) as tmp:
        root = Path(tmp)
        archive = root / "batch.tar"
        command = f"tar -C {shlex.quote(str(directory))} --exclude=.lock -cf - ."
        with archive.open("wb") as stream:
            subprocess.run([*ssh, command], stdout=stream, check=True)
        unpacked = root / "batch"
        with tarfile.open(archive) as contents:
            contents.extractall(unpacked, filter="data")
        run = Run(unpacked, None)
        records = {row["spec"]["pair_id"]: row for row in run.records("exp1")}
        if records.keys() != {row["id"] for row in works}:
            raise ValueError(f"{batch_name} is missing one or more output records.")
        for work in works:
            row = records[work["id"]]
            spec = row["spec"]
            if (spec["model"] != GENERATORS[model] or spec["prompt"] != artwork_prompt(work)
                    or spec["seed"] != seed_for(seed, "exp1", work["id"]) or spec["reference"] is not None):
                raise ValueError(f"Unexpected generation settings on {row['id']}.")
            run.image_hash(row)
        unpacked.rename(destination)
    subprocess.run([*ssh, f"rm -r -- {shlex.quote(str(directory))}"], check=True)


def start_batch(args, ssh, model, works):
    encoded_plan = (json.dumps(works, ensure_ascii=False, sort_keys=True) + "\n").encode()
    batch_name = f"batch-{sha256(encoded_plan).hexdigest()[:16]}-{model}"
    destination = args.runs / "exp1-batches" / batch_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    remote = args.remote_dir
    directory = "runs/exp1-batches/" + batch_name
    stage_path = f"{directory}/intake.json"
    runtime = 'export PYTHONPATH="$PWD/qwen21-runtime"\n' if model == "qwen-image" else ""
    placement = ["--flux-placement", "split-text"] if model == "flux" else []
    generation = shlex.join([
        "venv/bin/python", "-u", "-m", "geometry", "--run", directory, "--seed", str(args.seed),
        "--image-model", model, *placement,
        "--qwen-image-placement", args.qwen_image_placement,
        "--qwen-cpu-embeddings", "--qwen-max-new-tokens", "256",
        "exp1", "--text-plan", stage_path,
    ])
    script = f"""
set -eu
cd {shlex.quote(str(remote))}
mkdir -p {directory}
cat > {stage_path}.incoming
mv {stage_path}.incoming {stage_path}
export LD_LIBRARY_PATH="$PWD/cuda-driver"
export HF_HUB_CACHE="$PWD/hub" HF_HUB_OFFLINE=1
{runtime}
flock .exp1-gpu.lock {generation} 2>&1 | tee -a {directory}/generate.log
"""
    # Propagate the generator's exit status through tee on the GPU host.
    command = "bash -o pipefail -c " + shlex.quote(script)
    print(f"Generating {len(works)} works with {model} in {batch_name}.", flush=True)
    subprocess.run([*ssh, command], input=encoded_plan, check=True)
    archive_batch(ssh, remote, batch_name, destination, works, model, args.seed)
    print(f"Archived {len(works)} {model} outputs to {destination}.", flush=True)


def run_batches(args):
    ssh = ["ssh", "-S", str(args.ssh_socket), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.ssh_target]
    manifest = args.inputs / "artworks.json"
    completed = completed_by_model(args.runs, seed=args.seed, verify=True)
    revision = None
    while True:
        current = manifest.stat().st_mtime_ns
        if revision != current:
            works = ordered_works(read_artworks(args.inputs))
            revision = current
            print(f"Using {len(works)} approved works.", flush=True)
        for model in args.model:
            pending_file = args.runs / f".exp1-{model}-{args.seed}.pending.json"
            pending = read_json(pending_file) if pending_file.is_file() else []
            batch = [row for row in pending if row["id"] not in completed[model]]
            if not batch:
                pending_file.unlink(missing_ok=True)
                batch = [row for row in works if row["id"] not in completed[model]][:args.batch_size]
                if not batch:
                    continue
                write_json(pending_file, batch)
            # Budget for the PNGs, transfer archive, extracted files, and metadata.
            reserve = 6_000_000 * len(batch) + 100_000_000
            workspace = args.inputs.parent
            free = shutil.disk_usage(workspace).free
            if min(STORAGE_LIMIT - directory_bytes(workspace), free - 2_000_000_000) < reserve:
                raise OSError("Insufficient workspace space for the next batch.")
            server_free = int(subprocess.check_output([
                *ssh, f"df -PB1 {shlex.quote(str(args.remote_dir))} | awk 'END {{print $4}}'",
            ]))
            if server_free < reserve:
                raise OSError("Insufficient server space for the next batch.")
            start_batch(args, ssh, model, batch)
            completed[model].update(row["id"] for row in batch)
            pending_file.unlink()
        if all(all(row["id"] in completed[model] for row in works) for model in args.model):
            if args.until is None or args.until.exists():
                if manifest.stat().st_mtime_ns == revision:
                    return
            time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--ssh-target", required=True)
    parser.add_argument("--ssh-socket", type=Path, required=True)
    parser.add_argument("--remote-dir", type=PurePosixPath, default=PurePosixPath("/root/hss279-pilot"))
    parser.add_argument("--model", choices=tuple(GENERATORS), action="append")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--qwen-image-placement", choices=("model-offload", "sequential", "split-text"),
                        default="split-text")
    parser.add_argument("--until", type=Path, help="Continue taking new work until this intake completion marker exists.")
    parser.add_argument("--seed", type=int, default=279)
    args = parser.parse_args()
    if args.batch_size < 1 or not args.remote_dir.is_absolute():
        parser.error("Provide a positive batch size and an absolute remote directory.")
    args.inputs, args.runs = args.inputs.resolve(), args.runs.resolve()
    args.model = list(dict.fromkeys(args.model)) if args.model else list(GENERATORS)
    args.runs.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for model in sorted(args.model):
            lock = locks.enter_context((args.runs / f".exp1-{model}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_batches(args)


if __name__ == "__main__":
    main()
