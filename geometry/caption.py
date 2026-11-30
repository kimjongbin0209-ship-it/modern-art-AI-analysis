"""Add text-only generation briefs to museum intake rows."""

import argparse
import colorsys
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

from PIL import Image

from .study import artwork_prompt, atomic_path, digest, image_rgb, read_json, write_json


BLIP = {
    "id": "Salesforce/blip-image-captioning-base",
    "revision": "82a37760796d32b1411fe092ab5d4e227313294b",
}
HUES = ("red", "orange", "yellow", "green", "green", "turquoise", "blue", "blue", "violet", "purple", "pink", "red")


def color_name(rgb):
    hue, saturation, value = colorsys.rgb_to_hsv(*(component / 255 for component in rgb))
    if value < 0.19:
        return "near black"
    if saturation < 0.19:
        return "off-white" if value > 0.8 else "gray"
    if 0.04 < hue < 0.14 and value < 0.65:
        return "earth brown"
    return HUES[int(hue * len(HUES)) % len(HUES)]


def format_description(image):
    ratio = image.width / image.height
    orientation = "wide horizontal" if ratio > 1.15 else "upright" if ratio < 0.87 else "roughly square"
    sample = image.resize((64, 64)).quantize(colors=7)
    palette = sample.getpalette()
    names = []
    for count, index in sorted(sample.getcolors(), reverse=True):
        color = color_name(palette[3 * index:3 * index + 3])
        if count >= 240 and color not in names:
            names.append(color)
    return f"{orientation} composition with a palette dominated by " + ", ".join(names[:3])


def scrub_identity(text, row):
    for name in (row["artist"], row["title"]):
        words = re.findall(r"\w+", name)
        if words:
            expression = r"\b" + r"\W+".join(re.escape(word) for word in words) + r"\b"
            text = re.sub(expression, "", text, flags=re.IGNORECASE)
    return " ".join(text.split()).strip(" ,.;")


def annotation(row, image, text):
    thumb = row.get("caption_input")
    subject = scrub_identity(text, row) or "visual composition"
    form = scrub_identity(thumb["form"] if thumb else format_description(image), row) or "clear arrangement"
    medium = scrub_identity(row["medium"], row) or row["medium_group"].replace("-", " ")
    if row["medium_group"].endswith("-documentation"):
        medium = f"documentation of a work in {medium}"
    result = {
        **{key: value for key, value in row.items() if key != "caption_input"},
        "subject": subject, "form": form, "medium_catalogue": row["medium"],
        "medium": scrub_identity(medium, row) or "work on a visible support",
        "brief_method": {
            "caption": BLIP, "form": "coarse orientation and color palette",
            "caption_input": thumb["sha256"] if thumb else row["reproduction_sha256"],
            "caption_preprocessing": "JPEG, longest edge at most 384 px, quality 78" if thumb else "source",
        },
    }
    artwork_prompt(result)
    return result


def annotate(intake, images, output, device, batch_size):
    from huggingface_hub import hf_hub_download
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    manifest = hf_hub_download(BLIP["id"], "config.json", revision=BLIP["revision"], local_files_only=True)
    snapshot = str(Path(manifest).parent)
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained(snapshot, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(snapshot, torch_dtype=dtype, local_files_only=True)
    model.to(device).eval()
    rows = read_json(intake)
    results = {row["id"]: row for row in read_json(output)} if output.exists() else {}
    pending = []
    for row in rows:
        current = results.get(row["id"])
        if current is None:
            pending.append(row)
        elif current["reproduction_sha256"] != row["reproduction_sha256"]:
            raise ValueError(f"Reproduction changed for {row['id']}.")
    rejects = output.with_suffix(".excluded.json")
    rejected = read_json(rejects) if rejects.exists() else {}
    for start in range(0, len(pending), batch_size):
        block = pending[start:start + batch_size]
        photos = []
        for work in block:
            thumb = work.get("caption_input")
            file = images / (thumb["path"] if thumb else work["image"])
            if digest(file) != (thumb["sha256"] if thumb else work["reproduction_sha256"]):
                raise ValueError(f"Wrong reproduction hash for {work['id']}.")
            photos.append(image_rgb(file))
        tensor = processor(images=photos, return_tensors="pt").to(device, dtype=dtype)
        with torch.inference_mode():
            captions = processor.batch_decode(
                model.generate(**tensor, max_new_tokens=24, num_beams=3), skip_special_tokens=True,
            )
        for row, image, text in zip(block, photos, captions, strict=True):
            try:
                results[row["id"]] = annotation(row, image, text)
                rejected.pop(row["id"], None)
            except ValueError as error:
                rejected[row["id"]] = str(error)
        if (start // batch_size) % 8 == 0:
            write_json(output, list(results.values()))
            write_json(rejects, rejected)
            print(f"Captioned {len(results)} of {len(rows)} works.", flush=True)
    write_json(output, list(results.values()))
    write_json(rejects, rejected)
    print(f"Captioned {len(results)} of {len(rows)} works.", flush=True)


def add_archive_data(archive, path, data):
    info = tarfile.TarInfo(path)
    info.size = len(data)
    archive.addfile(info, BytesIO(data))


def prepare(intake, images, output, skip):
    prior = {row["id"] for row in read_json(skip)} if skip else set()
    rows = [row for row in read_json(intake) if row["id"] not in prior and row.get("stored_locally", True)]
    with atomic_path(output) as temp, tarfile.open(temp, "w") as archive:
        for name in ("__init__.py", "caption.py", "study.py"):
            archive.add(Path(__file__).with_name(name), f"geometry/{name}")
        for row in rows:
            source = images / row["image"]
            if digest(source) != row["reproduction_sha256"]:
                raise ValueError(f"Wrong reproduction hash for {row['id']}.")
            photo = image_rgb(source)
            form = format_description(photo)
            photo.thumbnail((384, 384), Image.Resampling.BICUBIC)
            preview = BytesIO()
            photo.save(preview, format="JPEG", quality=78, optimize=True)
            payload = preview.getvalue()
            preview_path = f"derivatives/{row['id']}.jpg"
            row["caption_input"] = {"path": preview_path, "sha256": sha256(payload).hexdigest(), "form": form}
            add_archive_data(archive, f"intake-images/{preview_path}", payload)
        add_archive_data(archive, "intake.json", json.dumps(rows, ensure_ascii=False).encode())
    print(f"Prepared {len(rows)} caption previews in {output.stat().st_size} bytes.", flush=True)


def merge(intake, images, output):
    works = {row["id"]: row for row in read_json(output)}
    for row in read_json(intake):
        if row["id"] in works and works[row["id"]] != row:
            raise ValueError(f"Conflicting brief for {row['id']}.")
        if digest(images / row["image"]) != row["reproduction_sha256"]:
            raise ValueError(f"Wrong source reproduction for {row['id']}.")
        artwork_prompt(row)
        works[row["id"]] = row
    write_json(output, list(works.values()))
    print(f"{len(works)} verified works have generation briefs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("inputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Prepare a compact preview archive for the GPU host.")
    mode.add_argument("--merge", action="store_true", help="Verify returned captions and add them to artworks.json.")
    parser.add_argument("--skip", type=Path, help="An earlier intake manifest of records to exclude during packing.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.prepare:
        prepare(args.intake, args.images, args.output, args.skip)
    elif args.merge:
        merge(args.intake, args.images, args.output)
    else:
        annotate(args.intake, args.images, args.output, args.device, args.batch_size)


if __name__ == "__main__":
    main()
