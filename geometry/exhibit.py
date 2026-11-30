from pathlib import Path
import shutil

from .embeddings import ENCODERS
from .review import completed_proposals
from .study import atomic_path, image_rgb, read_json, write_json


def build_exhibit(run):
    directory = run.path / "exhibit"
    source = Path(__file__).with_name("gallery")
    directory.mkdir(exist_ok=True)
    for name in ("index.html", "exhibit.css", "exhibit.mjs"):
        shutil.copyfile(source / name, directory / name)

    def records_if_present(stage):
        return run.records(stage) if (run.path / "plans" / f"{stage}.json").exists() else []

    records = {stage: records_if_present(stage) for stage in ("exp1", "exp2", "exp3")}
    projections = {"space": {}, "collapse": {}}
    for scene, stage in (("space", "exp1"), ("collapse", "exp3")):
        for encoder in ENCODERS:
            path = run.path / "analysis" / f"{stage}-{encoder}.json"
            if path.is_file():
                projections[scene][encoder] = read_json(path)
    proposals = []
    if records["exp2"]:
        for proposal, images in completed_proposals(run):
            props = {k: proposal["result"][k] for k in ("initial", "applied", "rationale", "concept")}
            props.update({
                "id": proposal["id"], "condition": proposal["spec"]["condition"],
                "title": proposal["spec"]["paradigm_title"], "slot": proposal["spec"]["slot"],
                "images": [image["id"] for image in images],
            })
            proposals.append(props)
    initial = [
        {"id": row["id"], "title": row["spec"]["title"], "path": row["spec"]["id"],
         "artist": row["spec"].get("artist"),
         "source": row["spec"]["source"], "rules": row["spec"]["rules"]}
        for row in records["exp3"] if row["spec"]["kind"] == "starter"
    ]
    baseline = run.path / "analysis" / "starters.json"
    data = {
        **projections, "expansion": proposals, "initial": initial,
        "baseline": read_json(baseline)["encoders"] if baseline.is_file() else {},
        "backend": run.settings["backend"], "counts": {key: len(rows) for key, rows in records.items()},
    }
    for rows in records.values():
        for row in rows:
            run.image_hash(row)
            image = image_rgb(run.image_path(row))
            image.thumbnail((1000, 1000))
            with atomic_path(directory / "artworks" / f"{row['id']}.webp") as path:
                image.save(path, format="WEBP", quality=88)
    write_json(directory / "data.json", data)
    print(f"Exhibit ready at {directory}", flush=True)
