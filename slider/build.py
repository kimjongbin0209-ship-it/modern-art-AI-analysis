"""Rebuild the viewer as offline HTML or a Cloudflare Pages upload ZIP."""

import argparse
from base64 import b64decode
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


SLIDER_DIR = Path(__file__).resolve().parent
DATA_TAG = '<script id="artwork-data" type="application/json">'
DATA_SLOT = "__ARTWORK_DATA__"
IMAGE_EXTENSIONS = {"data:image/png;base64": "png", "data:image/webp;base64": "webp"}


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


def write_viewer(notes, output):
    template = (SLIDER_DIR / "view.html").read_text(encoding="utf-8")
    if template.count(DATA_SLOT) != 1:
        raise ValueError("The viewer template needs one artwork data slot")
    before, _, after = template.partition(DATA_SLOT)
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)
    output.write(before)
    for chunk in encoder.iterencode(notes):
        output.write(chunk.replace("<", "\\u003c"))
    output.write(after)


def add_web_image(archive, filename, data_url):
    media_type, _, data = data_url.partition(",")
    if media_type not in IMAGE_EXTENSIONS or not data:
        raise ValueError(f"Unsupported artwork image at {filename}")
    asset = f"{filename}.{IMAGE_EXTENSIONS[media_type]}"
    archive.writestr(asset, b64decode(data, validate=True))
    return f"./{asset}"


def write_pages_archive(notes, destination):
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for number, artwork in enumerate(notes.values(), start=1):
            folder = f"images/{number:02d}"
            artwork["source"] = add_web_image(archive, f"{folder}/00-source", artwork["source"])
            for stage, edit in enumerate(artwork["edits"], start=1):
                edit["image"] = add_web_image(archive, f"{folder}/{stage:02d}-flux", edit["image"])

        page = StringIO()
        write_viewer(notes, page)
        archive.writestr("index.html", page.getvalue())


def build(bundle, destination, *, pages=False):
    notes = json.loads((SLIDER_DIR / "annotations.json").read_text(encoding="utf-8"))
    add_images(notes, read_images(bundle))

    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        if pages:
            write_pages_archive(notes, pending)
        else:
            with pending.open("w", encoding="utf-8", newline="\n") as output:
                write_viewer(notes, output)
        pending.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Existing HTML containing the artwork images")
    parser.add_argument("output", type=Path, help="Path to write the offline HTML or Pages ZIP")
    parser.add_argument("--pages", action="store_true", help="Write a Cloudflare Pages Direct Upload ZIP")
    args = parser.parse_args()
    build(args.bundle, args.output, pages=args.pages)


if __name__ == "__main__":
    main()
