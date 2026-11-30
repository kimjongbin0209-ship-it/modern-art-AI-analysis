"""Select the balanced experiment 1 cohort and prune unused reproductions."""

import argparse
from collections import Counter
from pathlib import Path
import re

from .collection import first_year, normalized
from .study import MOVEMENTS, artwork_prompt, contained_path, digest, read_artworks, read_json, seed_for, write_json


PER_MOVEMENT = 60
MAX_PER_ARTIST = 5


def artist_of(row):
    return normalized(row["artist"])


def source_of(row):
    return row.get("collection", "HSS279 lecture")


def decade_of(row):
    year = first_year(row["year"])
    return 10 * (year // 10) if year else 0


def eligible(row):
    if "brief_method" not in row:
        return True
    subject = row["subject"]
    return len(re.findall(r"\w+", subject)) >= 5 and not re.search(r"\b(?:18|19|20)[0-9]{2}\b", subject)


def balanced_group(group, seed):
    chosen = [row for row in group if "brief_method" not in row]
    available = {row["id"]: row for row in group if "brief_method" in row and eligible(row)}
    artist_counts = Counter(artist_of(row) for row in chosen)
    medium_counts = Counter(row["medium_group"] for row in chosen)
    source_counts = Counter(source_of(row) for row in chosen)
    decade_counts = Counter(decade_of(row) for row in chosen)
    artist_inventory = artist_counts + Counter(artist_of(row) for row in available.values())
    artist_limit = next(
        (cap for cap in range(max(artist_counts.values(), default=1), MAX_PER_ARTIST + 1)
         if sum(min(count, cap) for count in artist_inventory.values()) >= PER_MOVEMENT),
        None,
    )
    if artist_limit is None or len(chosen) > PER_MOVEMENT:
        raise ValueError("Insufficient eligible works for the planned sample and artist cap.")

    def priority(row):
        return (
            artist_counts[artist_of(row)], medium_counts[row["medium_group"]],
            source_counts[source_of(row)], decade_counts[decade_of(row)],
            seed_for(seed, "exp1-cohort", row["id"]),
        )

    while len(chosen) < PER_MOVEMENT:
        row = min((row for row in available.values() if artist_counts[artist_of(row)] < artist_limit), key=priority)
        del available[row["id"]]
        chosen.append(row)
        artist_counts[artist_of(row)] += 1
        medium_counts[row["medium_group"]] += 1
        source_counts[source_of(row)] += 1
        decade_counts[decade_of(row)] += 1
    return chosen, {
        "pairs": len(chosen), "artists": len(artist_counts), "artist_cap": artist_limit,
        "works_per_artist": dict(artist_counts), "medium_groups": dict(medium_counts),
        "sources": dict(source_counts), "decades": dict(decade_counts),
    }


def select(inputs, pool, seed):
    rows = read_json(pool)
    selected, counts = [], {}
    for movement in MOVEMENTS:
        group, summary = balanced_group([row for row in rows if row["movement"] == movement], seed)
        selected.extend(group)
        counts[movement] = summary
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Duplicate IDs in the selected set.")
    for row in selected:
        path = contained_path(inputs, row["image"])
        if not path.is_file() or ("reproduction_sha256" in row and digest(path) != row["reproduction_sha256"]):
            raise ValueError(f"Missing or altered reproduction for {row['id']}.")
        artwork_prompt(row)
    write_json(inputs / "artworks.json", selected)
    write_json(inputs / "exp1_cohort.json", {
        "seed": seed, "human_works": len(selected), "images_per_model": len(selected),
        "directly_described": sum("brief_method" not in row for row in selected),
        "eligible_pool": len(rows), "selection": "retain directly reviewed works, expand up to 60 per movement",
        "priority": ["artist", "medium group", "source", "decade", "seeded tie-break"],
        "counts": counts, "selected_ids": [row["id"] for row in selected],
    })
    print(f"Selected {len(selected)} works across {len(counts)} movements.")


def prune(inputs):
    retained = read_artworks(inputs)
    keep = {row["image"] for row in retained}
    for manifest in ("starters.json", "human_archive.json"):
        path = inputs / manifest
        if path.is_file():
            keep.update(row["image"] for row in read_json(path))
    intake = inputs / "museum_intake.json"
    rows = read_json(intake)
    archive_dir = (inputs / "museum_artworks").resolve()
    removal = {}
    for row in rows:
        path = contained_path(inputs, row["image"])
        row["stored_locally"] = row["image"] in keep
        if not row["stored_locally"] and path.is_file():
            if path.parent != archive_dir or digest(path) != row["reproduction_sha256"]:
                raise ValueError(f"Refusing to prune an unexpected image for {row['id']}.")
            removal[path] = path.stat().st_size
    for path in removal:
        path.unlink()
    write_json(intake, rows)
    read_artworks(inputs)
    print(f"Removed {len(removal)} unselected reproductions ({sum(removal.values())} bytes).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--seed", type=int, default=279)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pool", type=Path)
    mode.add_argument("--prune", action="store_true")
    args = parser.parse_args()
    if args.prune:
        prune(args.inputs)
    else:
        select(args.inputs, args.pool, args.seed)


if __name__ == "__main__":
    main()
