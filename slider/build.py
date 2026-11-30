"""Rebuild the offline viewer using images from an existing viewer HTML."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SLIDER_DIR = Path(__file__).resolve().parent
DATA_TAG = '<script id="artwork-data" type="application/json">'
DATA_SLOT = "__ARTWORK_DATA__"


def read_images(bundle):
    _, found, body = bundle.read_text(encoding="utf-8").partition(DATA_TAG)
    payload, closed, _ = body.partition("</script>")
    if not found or not closed:
        raise ValueError(f"Artwork data is missing in {bundle}")
    return json.loads(payload)


def add_images(annotations, images):
    if annotations.keys() != images.keys():
        raise ValueError("The artwork IDs in the annotations and image bundle must match")

    for artwork_id, artwork in annotations.items():
        stored = images[artwork_id]
        artwork["source"] = stored["source"]
        for stage, saved_stage in zip(artwork["edits"], stored["edits"], strict=True):
            if stage["referenceStage"] != saved_stage["referenceStage"]:
                raise ValueError(f"The reference stages do not match for {artwork_id}")
            stage["image"] = saved_stage["image"]


def build(bundle, destination):
    notes = json.loads((SLIDER_DIR / "annotations.json").read_text(encoding="utf-8"))
    add_images(notes, read_images(bundle))

    template = (SLIDER_DIR / "view.html").read_text(encoding="utf-8")
    if template.count(DATA_SLOT) != 1:
        raise ValueError("The viewer template needs one artwork data slot")
    before, _, after = template.partition(DATA_SLOT)
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)

    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        with pending.open("w", encoding="utf-8", newline="\n") as output:
            output.write(before)
            for chunk in encoder.iterencode(notes):
                output.write(chunk.replace("<", "\\u003c"))
            output.write(after)
        pending.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Existing HTML containing the artwork images")
    parser.add_argument("output", type=Path, help="Path to write the rebuilt offline HTML")
    args = parser.parse_args()
    build(args.bundle, args.output)


if __name__ == "__main__":
    main()
