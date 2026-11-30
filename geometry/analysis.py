from collections import defaultdict
import csv
from statistics import median

import numpy as np

from .collection import normalized
from .embeddings import ENCODERS, embeddings
from .study import BUDGET, LOOP_CONDITIONS, MOVEMENTS, atomic_path, read_json, seed_for, write_json


def squared_distances(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    squared = (left * left).sum(axis=1)[:, None] + (right * right).sum(axis=1)[None, :]
    return np.maximum(squared - 2 * np.einsum("ij,kj->ik", left, right), 0)


def upper_triangle(matrix):
    return matrix[np.triu_indices(len(matrix), k=1)]


def mean_distance(vectors):
    if len(vectors) < 2:
        raise ValueError("Mean pairwise distance needs at least two artworks.")
    return float(np.sqrt(upper_triangle(squared_distances(vectors, vectors))).mean())


def effective_rank(vectors):
    centered = np.asarray(vectors, dtype=np.float64) - np.mean(vectors, axis=0, dtype=np.float64)
    gram = np.einsum("ij,kj->ik", centered, centered)
    eigenvalues = np.linalg.eigvalsh(gram)
    tolerance = max(0.0, float(eigenvalues[-1])) * len(vectors) * np.finfo(float).eps
    spectrum = eigenvalues[eigenvalues > tolerance]
    if not len(spectrum):
        return 0.0
    probabilities = spectrum / spectrum.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def coverage(own_squared, cross_squared, neighbors):
    own_squared = own_squared.copy()
    np.fill_diagonal(own_squared, np.inf)
    kth_index = min(neighbors, len(own_squared) - 1) - 1
    radius_squared = np.partition(own_squared, kth_index, axis=1)[:, kth_index]
    return float(np.mean(cross_squared.min(axis=1) <= radius_squared + 1e-12))


def compare(left, right, bandwidth, neighbors=5):
    ll = squared_distances(left, left)
    rr = squared_distances(right, right)
    lr = squared_distances(left, right)
    scale = 2 * bandwidth**2
    mmd = np.exp(-upper_triangle(ll) / scale).mean() + np.exp(-upper_triangle(rr) / scale).mean()
    mmd -= 2 * np.exp(-lr / scale).mean()
    return {
        "mmd2_unbiased": float(mmd),
        "left_covered_by_right": coverage(ll, lr, neighbors),
        "right_covered_by_left": coverage(rr, lr.T, neighbors),
        "left_mean_distance": float(np.sqrt(upper_triangle(ll)).mean()),
        "right_mean_distance": float(np.sqrt(upper_triangle(rr)).mean()),
        "left_effective_rank": effective_rank(left),
        "right_effective_rank": effective_rank(right),
    }


def projection(vectors, seed):
    from umap import UMAP

    reducer = UMAP(
        n_neighbors=min(15, len(vectors) - 1), n_components=2, min_dist=0.1,
        metric="euclidean", random_state=seed, n_jobs=1, init="random",
    )
    return reducer.fit_transform(vectors).tolist()


def csv_rows(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}.")
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pilot_report(run):
    records = run.records("pilot")
    if len(records) != BUDGET["pilot"]:
        raise ValueError(f"Pilot is incomplete. Found {len(records)} of {BUDGET['pilot']} images.")
    rows = []
    for mode in ("text", "edit"):
        selected = [row for row in records if row["spec"]["mode"] == mode]
        for row in selected:
            image_hash = run.image_hash(row)
            rows.append({"id": row["id"], "mode": mode, "sha256": image_hash, **row["measurement"]})
    summary = []
    for mode in ("text", "edit"):
        selected = [row for row in rows if row["mode"] == mode]
        summary.append({
            "mode": mode,
            "count": len(selected),
            "median_image_seconds": median(row["seconds"] for row in selected),
            "max_allocated_mib": max((row["peak_allocated_mib"] for row in selected
                                      if row["peak_allocated_mib"] is not None), default=None),
            "max_reserved_mib": max((row["peak_reserved_mib"] for row in selected
                                     if row["peak_reserved_mib"] is not None), default=None),
        })
    csv_rows(run.path / "analysis" / "pilot-images.csv", rows)
    write_json(run.path / "analysis" / "pilot.json", {"backend": run.settings["backend"], "summary": summary})


def starter_report(run, initial, device, batch_size):
    rows = list(initial.values())
    results = {}
    for encoder in ENCODERS:
        matrix = embeddings(run, rows, encoder, device, batch_size)
        results[encoder] = {
            "dimension": matrix.shape[1], "D0": mean_distance(matrix),
            "effective_rank": effective_rank(matrix),
            "l2_norm_range": [float(np.linalg.norm(matrix, axis=1).min()),
                              float(np.linalg.norm(matrix, axis=1).max())],
        }
    write_json(run.path / "analysis" / "starters.json", {
        "backend": run.settings["backend"], "device": device,
        "artworks": [row["id"] for row in rows], "encoders": results,
    })
    print(f"Saved {run.path / 'analysis' / 'starters.json'}", flush=True)


def group_metrics(pairs, human, generated, bandwidth):
    groups = [("all", "all", list(range(len(pairs))))]
    for kind, field in (("movement", "movement"), ("medium", "medium_group")):
        for label in sorted({row["spec"][field] for row in pairs}):
            indices = [i for i, row in enumerate(pairs) if row["spec"][field] == label]
            if len(indices) >= 2:
                groups.append((kind, label, indices))
    return [
        {"group": group, "label": label, "n_per_side": len(indices), "k": min(5, len(indices) - 1),
         **compare(human[indices], generated[indices], bandwidth)}
        for group, label, indices in groups
    ]


def split_metrics(pairs, human, generated, bandwidth, seed, repeats):
    rng = np.random.default_rng(seed)
    strata = [[i for i, row in enumerate(pairs) if row["spec"]["movement"] == movement]
              for movement in MOVEMENTS]
    strata = [indices for indices in strata if len(indices) >= 2]
    if sum(len(indices) // 2 for indices in strata) < 2:
        return []
    rows = []
    for repeat in range(repeats):
        permutations = [rng.permutation(stratum) for stratum in strata]
        first = np.concatenate([p[:len(p) // 2] for p in permutations])
        second = np.concatenate([p[len(p) // 2:2 * (len(p) // 2)] for p in permutations])
        for name, left, right in (
            ("human-human", human[first], human[second]),
            ("human-ai-first", human[first], generated[first]),
            ("human-ai-second", human[second], generated[second]),
        ):
            rows.append({
                "split": repeat + 1, "comparison": name, "n_left": len(left),
                "n_right": len(right), **compare(left, right, bandwidth),
            })
    return rows


def nearest_neighbors(vectors, k):
    from scipy.spatial.distance import cdist

    neighbors = np.empty((len(vectors), k), dtype=int)
    for start in range(0, len(vectors), 256):
        stop = min(start + 256, len(vectors))
        distances = cdist(vectors[start:stop], vectors, "sqeuclidean")
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        neighbors[start:stop] = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return neighbors


def artist_intervals(artists, observed, baseline, repeats, seed):
    groups = defaultdict(list)
    for index, artist in enumerate(artists):
        groups[artist].append(index)
    if len(groups) < 2:
        return None
    pair_stats = np.concatenate([observed, observed - baseline], axis=1)
    cluster_means = np.stack([pair_stats[indices].mean(axis=0) for indices in groups.values()])
    counts = np.array([len(indices) for indices in groups.values()])
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(groups), size=(repeats, len(groups)))
    means = cluster_means[samples]
    mass = counts[samples, None]
    weighted_by_works = (means * mass).sum(axis=1) / mass.sum(axis=1)
    weighted_by_artists = means.mean(axis=1)

    def interval(result):
        return np.quantile(result, [0.025, 0.975], axis=0).T

    return np.concatenate([interval(weighted_by_works), interval(weighted_by_artists)])


def matched_alignment(
    pairs, human, generated, seed, *, k=10, repeats=1000,
    permutation_strata=("movement", "medium_group"),
):
    n = len(pairs)
    if n < 2 or len(human) != n or len(generated) != n or k < 1 or repeats < 1:
        raise ValueError("Alignment needs two equally sized paired groups, with positive k and repetition count.")
    k = min(k, n - 1)
    human = np.asarray(human, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    human_neighbors = nearest_neighbors(human, k)
    generated_neighbors = nearest_neighbors(generated, k)
    pair_indices = np.arange(n)
    labels = [row["spec"].get("artist") or row["spec"].get("id") or str(index) for index, row in enumerate(pairs)]
    artists = [normalized(label) or label.casefold() for label in labels]
    artist_counts = defaultdict(int)
    for artist in artists:
        artist_counts[artist] += 1
    weights = np.array([1 / artist_counts[artist] for artist in artists])
    weights /= weights.sum()

    def pair_scores(order):
        inverse = np.empty_like(order)
        inverse[order] = pair_indices
        reordered = inverse[generated_neighbors[order]]
        overlap = (human_neighbors[:, :, None] == reordered[:, None, :]).any(axis=2).mean(axis=1)
        cosine = np.clip(np.einsum("ij,ij->i", human, generated[order]), -1, 1)
        return np.stack([cosine, overlap], axis=1)

    def score(values):
        return np.concatenate([values.mean(axis=0), (values * weights[:, None]).sum(axis=0)])

    strata = defaultdict(list)
    for i, artwork in enumerate(pairs):
        spec = artwork["spec"]
        strata[tuple(spec[field] for field in permutation_strata)].append(i)
    shufflable = [indices for indices in strata.values() if len(indices) > 1]
    observed_per_pair = pair_scores(pair_indices)
    observed = score(observed_per_pair)
    baseline_per_pair = np.zeros_like(observed_per_pair)
    shuffled = np.empty((repeats, len(observed)))
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        order = pair_indices.copy()
        for indices in shufflable:
            order[indices] = rng.permutation(indices)
        values = pair_scores(order)
        baseline_per_pair += values / repeats
        shuffled[repeat] = score(values)

    metrics = {}
    metrics_names = ("paired_cosine", "mutual_knn", "artist_weighted_cosine", "artist_weighted_mutual_knn")
    intervals = artist_intervals(
        artists, observed_per_pair, baseline_per_pair, repeats, seed_for(seed, "artist-bootstrap"),
    )
    for index, name in enumerate(metrics_names):
        baseline = shuffled[:, index]
        baseline_mean = float(baseline.mean())
        metrics[name] = {
            "observed": float(observed[index]),
            "permuted_mean": baseline_mean,
            "permuted_interval_95": np.quantile(baseline, [0.025, 0.975]).tolist(),
            "difference_from_permuted_mean": float(observed[index] - baseline_mean),
        }
        if intervals is not None:
            offset = 0 if index < 2 else 2
            metrics[name].update(
                artist_cluster_interval_95=intervals[index + offset].tolist(),
                difference_cluster_interval_95=intervals[index + offset + 2].tolist(),
            )
    return {
        "pairs": n, "k": k, "permutations": repeats,
        "permutation_strata": list(permutation_strata),
        "shufflable_pairs": sum(len(indices) for indices in shufflable),
        "artists": len(artist_counts),
        "bootstrap_resamples": repeats if intervals is not None else 0,
        **metrics,
    }


def experiment_one_analysis(run, rows, encoder, device, batch_size, repeats, *, available=False):
    human = {row["spec"]["id"]: row for row in rows if row["spec"]["kind"] == "human"}
    generated = {row["spec"]["pair_id"]: row for row in rows if row["spec"]["kind"] == "generated"}
    plan_ids = {row["id"] for row in read_json(run.path / "plans" / "exp1.json")}
    if len(human) + len(generated) != len(rows) or human.keys() - plan_ids or generated.keys() - human.keys():
        raise ValueError("Experiment 1 records do not match the artwork plan.")
    if not available and plan_ids != generated.keys():
        raise ValueError(f"Experiment 1 is incomplete. Found {len(generated)} of {len(plan_ids)} planned pairs.")
    pair_ids = sorted(generated)
    if len(pair_ids) < 4:
        raise ValueError("Experiment 1 analysis needs at least four completed pairs.")
    originals = [human[uid] for uid in pair_ids]
    candidates = [generated[uid] for uid in pair_ids]
    matrix = embeddings(run, originals + candidates, encoder, device, batch_size)
    original_vectors, candidate_vectors = np.split(matrix, 2)
    positive = upper_triangle(squared_distances(matrix, matrix))
    positive = positive[positive > 1e-12]
    if not len(positive):
        raise ValueError("Cannot select a positive RBF bandwidth from identical embeddings.")
    bandwidth = float(np.median(np.sqrt(positive)))
    groups = group_metrics(originals, original_vectors, candidate_vectors, bandwidth)
    splits = split_metrics(originals, original_vectors, candidate_vectors, bandwidth, run.seed, repeats)
    alignment = matched_alignment(originals, original_vectors, candidate_vectors, run.seed, k=3 if available else 10)
    points = []
    for point, row in zip(projection(matrix, run.seed), originals + candidates, strict=True):
        spec = row["spec"]
        points.append({
            "id": row["id"], "xy": point, "origin": "Human" if spec["kind"] == "human" else "AI",
            "movement": MOVEMENTS[spec["movement"]], "medium": spec["medium_group"],
            "label": spec.get("title") or f"AI study {spec['pair_id']}", "artist": spec.get("artist"),
            "source": spec.get("source"), "prompt": spec.get("prompt"),
        })
    label = f"exp1-{encoder}{'-staged' if available else ''}"
    prefix = run.path / "analysis" / label
    csv_rows(prefix.with_suffix(".groups.csv"), groups)
    if splits:
        csv_rows(prefix.with_suffix(".splits.csv"), splits)
    write_json(prefix.with_suffix(".json"), {
        "backend": run.settings["backend"], "encoder": encoder,
        "bandwidth": bandwidth, "split_repeats": repeats if splits else 0, "groups": groups, "points": points,
        "staged": available, "pair_ids": pair_ids,
        "image_model": generated[pair_ids[0]]["spec"]["model"],
        "alignment": alignment,
    })


def experiment_two_analysis(run, rows, encoder, device, batch_size):
    if len(rows) != 72:
        raise ValueError(f"Experiment 2 needs 72 images. Found {len(rows)}.")
    vectors = embeddings(run, rows, encoder, device, batch_size)
    proposals = defaultdict(list)
    fixed = defaultdict(list)
    for row, vector in zip(rows, vectors, strict=True):
        spec = row["spec"]
        proposals[spec["proposal"]].append((row, vector))
        if spec["condition"] == "fixed":
            fixed[(spec["paradigm"], spec["slot"])].append(vector)
    table = []
    for uid, samples in sorted(proposals.items()):
        spec = samples[0][0]["spec"]
        reference = fixed[(spec["paradigm"], 3 - spec["slot"])]
        if len(samples) != 2 or len(reference) != 2:
            raise ValueError(f"Expected two renders for {uid} and its fixed reference.")
        table.append({
            "proposal": uid, "paradigm": spec["paradigm"], "condition": spec["condition"],
            "slot": spec["slot"], "mean_distance_to_fixed": float(
                np.sqrt(squared_distances([v for _, v in samples], reference)).mean()),
        })
    csv_rows(run.path / "analysis" / f"exp2-{encoder}.csv", table)
    if (run.path / "plans" / "archive2.json").is_file():
        archive = run.records("archive2")
        if len(archive) != 24:
            raise ValueError(f"Experiment 2 needs 24 historical artworks. Found {len(archive)}.")
        matrix = embeddings(run, archive, encoder, device, batch_size)
        fixed_archive = {
            (row["spec"]["paradigm"], row["spec"]["slot"]): vector
            for row, vector in zip(archive, matrix, strict=True) if row["spec"]["condition"] == "fixed"
        }
        historical = []
        for row, vector in zip(archive, matrix, strict=True):
            spec = row["spec"]
            baseline = fixed_archive[spec["paradigm"], 3 - spec["slot"]]
            historical.append({
                "id": row["id"], "paradigm": spec["paradigm"], "condition": spec["condition"],
                "slot": spec["slot"], "mean_distance_to_fixed": float(np.linalg.norm(vector - baseline)),
            })
        csv_rows(run.path / "analysis" / f"exp2-historical-{encoder}.csv", historical)


def experiment_three_analysis(run, rows, encoder, device, batch_size):
    if len(rows) != 200:
        raise ValueError(f"Experiment 3 needs 8 originals and 192 edits. Found {len(rows)} total.")
    matrix = embeddings(run, rows, encoder, device, batch_size)
    initial, paths = {}, {}
    plot = []
    coordinates = projection(matrix, run.seed)
    for row, vector, xy in zip(rows, matrix, coordinates, strict=True):
        spec = row["spec"]
        if spec["kind"] == "starter":
            initial[spec["id"]] = vector
            plot.append({"id": row["id"], "path": spec["id"], "generation": 0, "xy": xy,
                         "condition": None, "title": spec["title"], "source": spec["source"]})
        else:
            paths[spec["condition"], spec["generation"], spec["path_id"]] = vector
            plot.append({
                "id": row["id"], "path": spec["path_id"], "generation": spec["generation"],
                "condition": spec["condition"], "xy": xy, "reference": spec["reference"]["id"],
                "rule_before": spec["rule_before"], "rule_after": spec["rule_after"],
                "rule_changed": spec["rule_changed"], "prompt": spec["prompt"],
            })
    order = sorted(initial)
    start = np.stack([initial[path] for path in order])
    d0 = mean_distance(start)
    if d0 <= 0:
        raise ValueError("Initial diversity D0 must be positive.")
    metrics = []
    for condition in LOOP_CONDITIONS:
        for generation in range(9):
            current = (np.stack([paths[condition, generation, path] for path in order])
                       if generation else start)
            diversity = mean_distance(current)
            metrics.append({
                "condition": condition, "generation": generation, "D_t": diversity,
                "R_t": diversity / d0, "effective_rank": effective_rank(current),
                "delta_t": float(np.linalg.norm(current - start, axis=1).mean()),
            })
    prefix = run.path / "analysis" / f"exp3-{encoder}"
    csv_rows(prefix.with_suffix(".csv"), metrics)
    write_json(prefix.with_suffix(".json"), {
        "backend": run.settings["backend"], "encoder": encoder, "points": plot, "metrics": metrics,
    })
