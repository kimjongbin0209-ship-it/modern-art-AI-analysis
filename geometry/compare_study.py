"""Compare completed Human–FLUX–Qwen-Image sets across archived batches."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .analysis import compare, matched_alignment, squared_distances, upper_triangle
from .batches import GENERATORS
from .embeddings import ENCODERS, embeddings
from .study import MODELS, MOVEMENTS, Run, artwork_prompt, contained_path, digest, read_artworks, seed_for, write_json


class StudyImages:
    def __init__(self, path):
        self.path = path
        self.settings = {"backend": "cuda", "models": MODELS}

    def image_path(self, row):
        return row["image_path"]

    def image_hash(self, row):
        actual = digest(self.image_path(row))
        if row["sha256"] != actual:
            raise ValueError(f"Source changed for {row['id']}.")
        return actual


def archived_images(works, runs, seed):
    models = {model: {} for model in GENERATORS}
    directories = [runs / "exp1-flux", *sorted((runs / "exp1-batches").glob("*/"))]
    for directory in directories:
        if not (directory / "plans" / "exp1.json").is_file():
            continue
        run = Run(directory, None)
        if run.settings["backend"] != "cuda":
            continue
        model = run.settings.get("image_model", "flux")
        for row in run.records("exp1"):
            spec = row["spec"]
            if spec["kind"] != "generated":
                continue
            uid = spec["pair_id"]
            if uid not in works:
                raise ValueError(f"Unknown artwork {uid} in {directory}.")
            valid = (spec["model"] == GENERATORS[model] and spec["prompt"] == artwork_prompt(works[uid])
                     and spec["seed"] == seed_for(seed, "exp1", uid) and spec["reference"] is None)
            if not valid or (uid in models[model] and models[model][uid]["sha256"] != row["sha256"]):
                raise ValueError(f"Conflicting render for {model} / {uid}.")
            models[model][uid] = {**row, "image_path": run.image_path(row)}
    return models


def distribution_reference(originals, matrices, seed):
    rng = np.random.default_rng(seed)
    strata = [[i for i, row in enumerate(originals) if row["spec"]["movement"] == key] for key in MOVEMENTS]
    count = min(10, *(len(group) // 2 for group in strata))
    if count < 1:
        return None
    permutations = [rng.permutation(group) for group in strata]
    first = np.concatenate([indices[:count] for indices in permutations])
    second = np.concatenate([indices[count:2 * count] for indices in permutations])
    sample = np.concatenate([matrix[first] for matrix in matrices.values()] + [matrices["human"][second]])
    distances = upper_triangle(squared_distances(sample, sample))
    bandwidth = float(np.median(np.sqrt(distances[distances > 1e-12])))
    return {
        "count_per_movement": count, "bandwidth": bandwidth,
        "human-human": compare(matrices["human"][first], matrices["human"][second], bandwidth),
        **{f"{left}/{right}": compare(matrices[left][first], matrices[right][first], bandwidth)
           for left, right in combinations(matrices, 2)},
    }


def report(inputs, runs, output, seed, device, batch_size, available):
    works = {row["id"]: row for row in read_artworks(inputs, available=available)}
    archived = archived_images(works, runs, seed)
    counts = {model: len(rows) for model, rows in archived.items()}
    paired_ids = sorted(set.intersection(set(works), *(set(rows) for rows in archived.values())))
    if len(paired_ids) < 4 or (not available and len(paired_ids) != len(works)):
        raise ValueError(f"Human/model comparisons need the same works in all arms. Found {len(paired_ids)} of {len(works)}.")
    originals = [
        {
            "id": uid, "sha256": works[uid]["source_sha256"],
            "image_path": contained_path(inputs, works[uid]["image"]),
            "spec": {**works[uid], "brief_source": "BLIP" if "brief_method" in works[uid] else "direct"},
        }
        for uid in paired_ids
    ]
    records = {"human": originals, **{model: [rows[uid] for uid in paired_ids] for model, rows in archived.items()}}
    images = StudyImages(output)
    strata = ("movement", "medium_group", "brief_source")
    for encoder in ENCODERS:
        matrices = {name: embeddings(images, rows, encoder, device, batch_size) for name, rows in records.items()}
        evaluations = {}
        subsets = {
            "all": list(range(len(originals))),
            **{definition: [i for i, row in enumerate(originals) if row["spec"][field] == tag]
               for field, tags in (("movement", MOVEMENTS), ("brief_source", ("BLIP", "direct")))
               for tag in tags for definition in (f"{field}/{tag}",)},
        }
        for left, right in combinations(records, 2):
            evaluations[f"{left}/{right}"] = {
                name: matched_alignment(
                    [originals[i] for i in indices], matrices[left][indices], matrices[right][indices], seed,
                    k=3 if available else 10, permutation_strata=strata,
                )
                for name, indices in subsets.items() if len(indices) >= 4
            }
        write_json(output / f"comparison-{encoder}.json", {
            "encoder": encoder, "staged": available, "archive_counts": counts,
            "pair_ids": paired_ids, "movement_counts": dict(Counter(row["spec"]["movement"] for row in originals)),
            "comparisons": evaluations, "balanced_distribution": distribution_reference(originals, matrices, seed),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/exp1-comparison"))
    parser.add_argument("--seed", type=int, default=279)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--available", action="store_true", help="Report on completed three-way matches only.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    report(args.inputs, args.runs, args.output, args.seed, args.device, args.batch_size, args.available)


if __name__ == "__main__":
    main()
