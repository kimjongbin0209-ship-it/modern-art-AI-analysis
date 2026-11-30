"""Collect reproducible, museum-catalogued study inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from .study import atomic_path, image_rgb, read_json, write_json


STORAGE_LIMIT = 1_000_000_000_000
IMAGE_LIMIT = 8_000_000
COLLECTIONS = {
    "moma": "The Museum of Modern Art, New York",
    "tate": "Tate",
    "whitney": "Whitney Museum of American Art",
}
IMAGE_HOSTS = {"www.moma.org", "media.tate.org.uk", "whitneymedia.org"}
MOVEMENT_OVERRIDES = {
    "martha rosler": "conceptual-art",
}
LECTURE_DUPLICATES = {"moma-78386", "moma-80249", "moma-81324"}
MEDIA_GROUPS = {
    "painting": "painting", "drawings": "drawing", "drawing": "drawing",
    "paintings": "painting", "prints": "print", "print": "print", "portfolio": "print",
    "photograph": "photography", "photographs": "photography", "collage": "collage",
    "sculpture": "object-documentation", "sculptures": "object-documentation",
    "multiple": "object-documentation", "installation": "installation-documentation",
    "installations": "installation-documentation",
    "film": "performance-documentation", "video": "performance-documentation",
    "videos": "performance-documentation", "film and video": "performance-documentation",
}
MEDIUM_TERMS = (
    (r"\b(lithograph|screenprint|woodcut|etching|aquatint|intaglio|linocut|drypoint)", "print"),
    (r"\b(photograph|gelatin silver|chromogenic|photogram|cibachrome)", "photography"),
    (r"\b(video|super 8|16 mm|16mm)", "performance-documentation"),
    (r"\b(installation|fluorescent light)", "installation-documentation"),
    (r"\bcollage\b", "collage"),
    (r"\b(print|photoetching|monotype)", "print"),
    (r"\b(canvas|oil paint|acrylic paint)", "painting"),
    (r"\b(pencil|graphite|charcoal|crayon|ink|watercolour|gouache)", "drawing"),
    (r"\b(plastic|plaster|steel|marble|bronze|fibreglass|found objects|timber|wood)", "object-documentation"),
)


def normalized(value):
    flat = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"\w+", "".join(char for char in flat if not unicodedata.combining(char))))


def first_year(date):
    match = re.search(r"(?<!\d)19\d{2}(?!\d)", date)
    return int(match.group()) if match else None


def artist_ranges(registry):
    ranges = {}
    for movement, group in registry.items():
        for artist in group["artists"]:
            ranges.setdefault(normalized(artist), []).append((movement, group["years"]))
    return ranges


def movement_of(ranges, artist, year):
    if year is None:
        return None
    name = normalized(artist)
    options = [movement for movement, (start, end) in ranges.get(name, []) if start <= year <= end]
    return MOVEMENT_OVERRIDES.get(name, options[0]) if len(options) > 1 else next(iter(options), None)


def tate_artist(inverted):
    surname, separator, name = inverted.partition(",")
    return f"{name.strip()} {surname}" if separator else surname


def museum_row(catalogue, row):
    match catalogue:
        case "moma":
            if row["Cataloged"] != "Y":
                return None
            return (row["ObjectID"], row["Artist"], row["Title"], row["Date"], row["Medium"],
                    row["Classification"], row["CreditLine"], "", row["URL"], row["ImageURL"])
        case "tate":
            if row["artistRole"] != "artist":
                return None
            image = row["thumbnailUrl"].replace("http://www.tate.org.uk/art/images/", "https://media.tate.org.uk/art/images/")
            source = row["url"].replace("http://", "https://", 1)
            return (row["id"], tate_artist(row["artist"]), row["title"], row["dateText"] or row["year"], row["medium"],
                    "", row["creditLine"], row["thumbnailCopyright"], source, image)
        case "whitney":
            source = f"https://whitney.org/collection/works/{row['id']}"
            return (row["id"], row["artists"], row["title"], row["display_date"], row["medium"],
                    row["classification"], row["credit_line"], row["credit_line_repro"], source, None)
    raise ValueError(f"Unknown catalogue {catalogue}.")


def candidates(catalogues, ranges):
    for name, path in catalogues.items():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                values = museum_row(name, row)
                if values is None:
                    continue
                number, artist, title, date, medium, classification, credit, rights, source, image = values
                if not number.isdecimal() or not all(v.strip() for v in (title, medium, source)) or image == "":
                    continue
                if image is not None and urlparse(image).hostname not in IMAGE_HOSTS:
                    continue
                movement = movement_of(ranges, artist, first_year(date))
                if movement is None:
                    continue
                group = MEDIA_GROUPS.get(classification.casefold())
                if group is None:
                    group = next((tag for term, tag in MEDIUM_TERMS if re.search(term, medium.casefold())), None)
                if group is None:
                    continue
                yield {
                    "id": f"{name}-{number}", "movement": movement, "artist": artist, "title": title.strip(),
                    "year": date.strip(), "collection": COLLECTIONS[name], "collection_object_id": number,
                    "credit_line": credit, "image_rights": rights, "source": source, "reproduction_url": image,
                    "medium": medium.strip(), "medium_group": group, "selection_basis": "catalogue-artist-and-date",
                }


def request(url, limit):
    if urlparse(url).hostname == "media.tate.org.uk":
        result = subprocess.run(
            ["curl", "-fLsS", "--proto", "=https", "--proto-redir", "=https", "--max-time", "18",
             "--max-filesize", str(limit), url], capture_output=True,
        )
        if result.returncode:
            raise OSError(result.stderr.decode(errors="replace").strip())
        return result.stdout
    headers = {"User-Agent": "HSS279 university art research (educational use)"}
    with urlopen(Request(url, headers=headers), timeout=18) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Resource exceeds {limit} bytes.")
    return data


def whitney_image(row):
    url = "https://whitney.org/api/artworks/" + row["collection_object_id"]
    work = json.loads(request(url, 1_000_000))["data"]["attributes"]
    for image in work.get("images", []):
        for key in ("url", "large_url", "medium_url"):
            href = image.get(key)
            if isinstance(href, str) and urlparse(href).hostname in IMAGE_HOSTS:
                return href, work.get("alt_text") or work.get("visual_description")
    raise ValueError("No artwork reproduction in museum API.")


def fetch(row):
    try:
        url = row["reproduction_url"]
        if url is None:
            url, visual_description = whitney_image(row)
            row = {**row, "reproduction_url": url}
            if visual_description:
                row["museum_visual_description"] = visual_description
        payload = request(url, IMAGE_LIMIT)
        with Image.open(BytesIO(payload)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if min(image.size) < 128:
            raise ValueError("Image shorter than 128 pixels on its narrow side.")
        extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(opened.format)
        if extension is None:
            raise ValueError(f"Unexpected image format {opened.format}.")
        return (
            {**row, "image": f"museum_artworks/{row['id']}.{extension}",
             "reproduction_sha256": sha256(payload).hexdigest(), "reproduction_dimensions": list(image.size)},
            payload, image_digest(image),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return row, None, str(error)


def image_digest(image):
    return sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def same_work_key(row):
    title = normalized(row["title"])
    if title in ("untitled", "composition", "painting", "drawing", "abstract composition"):
        return None
    return normalized(row["artist"]), title, first_year(row["year"])


def directory_bytes(path):
    total = 0
    for file in path.rglob("*"):
        try:
            if file.is_file() and not file.is_symlink():
                total += file.stat().st_size
        except FileNotFoundError:
            continue
    return total


def collect(inputs, catalogues, registry, workers):
    manifest = inputs / "museum_intake.json"
    rejects_path = inputs / "museum_intake_exclusions.json"
    curated = read_json(inputs / "artworks.json")
    staged = read_json(manifest) if manifest.exists() else []
    rejects = read_json(rejects_path) if rejects_path.exists() else {}
    known = {row["id"] for row in curated + staged} | LECTURE_DUPLICATES
    signatures = {image_digest(image_rgb(inputs / row["image"])) for row in curated + staged
                  if row.get("stored_locally", True)}
    existing = {key for row in curated + staged if (key := same_work_key(row)) is not None}
    photos = {row.get("reproduction_url") for row in curated + staged} - {None}
    available = [row for row in candidates(catalogues, artist_ranges(registry)) if row["id"] not in known]
    print("Catalogue candidates", dict(Counter(row["movement"] for row in available)), flush=True)
    space = min(STORAGE_LIMIT - directory_bytes(inputs.parent), shutil.disk_usage(inputs).free - 2 * 10**9)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(available), 48):
            block = []
            for row in available[start:start + 48]:
                if same_work_key(row) in existing or row["reproduction_url"] in photos:
                    rejects[row["id"]] = "Duplicate work or reproduction."
                else:
                    block.append(row)
            for row, payload, signature in pool.map(fetch, block):
                key = same_work_key(row)
                if payload is None:
                    rejects[row["id"]] = signature
                    continue
                if row["id"] in known or signature in signatures or key in existing or row["reproduction_url"] in photos:
                    rejects[row["id"]] = "Duplicate work or reproduction."
                    continue
                space = min(space, shutil.disk_usage(inputs).free - 2 * 10**9)
                if len(payload) > space:
                    write_json(manifest, staged)
                    write_json(rejects_path, rejects)
                    raise OSError("Collection reached its storage limit.")
                with atomic_path(inputs / row["image"]) as target:
                    target.write_bytes(payload)
                space -= len(payload)
                known.add(row["id"])
                signatures.add(signature)
                if key is not None:
                    existing.add(key)
                photos.add(row["reproduction_url"])
                staged.append(row)
                rejects.pop(row["id"], None)
            write_json(manifest, staged)
            write_json(rejects_path, rejects)
            print(f"Collected {len(staged)} additional works; {len(rejects)} exclusions.", flush=True)
    return staged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--moma", type=Path)
    parser.add_argument("--tate", type=Path)
    parser.add_argument("--whitney", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    catalogues = {name: path for name in COLLECTIONS if (path := getattr(args, name)) is not None}
    if not catalogues or args.workers < 1:
        parser.error("Supply a museum CSV and a positive worker count.")
    collect(args.inputs.resolve(), catalogues, read_json(args.inputs / "movement_catalogue.json"), args.workers)


if __name__ == "__main__":
    main()
