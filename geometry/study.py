from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import re
import tempfile

from PIL import Image, ImageOps


MODELS = {
    "flux": {
        "id": "black-forest-labs/FLUX.2-klein-base-9B",
        "revision": "8e4154e4c94c6eb08644d0761d404e1c28d325c2",
    },
    "qwen": {
        "id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    },
    "dinov2": {
        "id": "facebook/dinov2-base",
        "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    },
    "siglip2": {
        "id": "google/siglip2-base-patch16-224",
        "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    },
}
QWEN_IMAGE_MODEL = {
    "id": "Qwen/Qwen-Image-2.1",
    "revision": "d26bb61231c349cf6b7896fa83353113880e1ba3",
}
MOVEMENTS = {
    "abstract-expressionism": "Abstract Expressionism",
    "art-informel": "Art Informel",
    "neo-dada-pop": "Neo-Dada & Pop Art",
    "minimalism-op": "Minimalism & Op Art",
    "conceptual-art": "Conceptual Art",
    "postmodernism": "Postmodernism",
}
PARADIGM_CONDITIONS = ("fixed", "ai-transformed", "human-transformed")
LOOP_CONDITIONS = ("independent", "recursive", "transformational")
BUDGET = {"pilot": 16, "exp1": 360, "exp2": 72, "exp3": 192}
RUBRIC = {
    "rule_transformation": "Does the work change a fundamental premise of the starting paradigm?",
    "novelty": "Does the rule open an expression that the starting paradigm excluded?",
    "conceptual_significance": "Does the change carry a concrete artistic meaning?",
    "implementation": "Do both images implement the rules stated in the manifesto?",
    "generative_potential": "Could these rules support several follow-up works?",
}
DEFAULT_SETTINGS = {
    "protocol": 1,
    "seed": 279,
    "size": 768,
    "steps": 50,
    "guidance": 4.0,
    "batch_size": 1,
    "dtype": "bfloat16",
    "qwen_max_new_tokens": 768,
    "qwen_temperature": 0.7,
    "qwen_top_p": 0.8,
    "qwen_top_k": 20,
    "models": MODELS,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        yield temp_path
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as temp_path:
        temp_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def digest(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    hashed = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        hashed.update(chunk)
    return hashed.hexdigest()


def seed_for(seed, *parts):
    key = json.dumps([seed, *parts], ensure_ascii=False).encode("utf-8")
    return int.from_bytes(sha256(key).digest()[:4], "big")


def image_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def save_image(path, image):
    with atomic_path(path) as temp_path:
        image.save(temp_path, format="PNG")


def clean_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value.strip()


def slug(value):
    value = clean_text(value, "id")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise ValueError(f"Invalid ID {value!r}. Use lowercase letters, digits, _ or -.")
    return value


def rule_set(data):
    if not isinstance(data, dict):
        raise ValueError("A rule set must be an object with premise and rules.")
    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("rules must be a nonempty list.")
    return {
        "premise": clean_text(data.get("premise"), "premise"),
        "rules": [clean_text(rule, "rule") for rule in rules],
    }


def contained_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Path must be inside {folder}: {name}")
    return path


def image_entries(folder, filename, required_fields):
    path = folder / filename
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of artwork records.")
    ids, hashes, loaded = set(), set(), []
    for row in rows:
        uid = slug(row.get("id"))
        entry = {key: clean_text(row.get(key), f"{uid}.{key}") for key in required_fields}
        image_path = contained_path(folder, entry["image"])
        image_rgb(image_path)
        content_hash = digest(image_path)
        if row.get("reproduction_sha256", content_hash) != content_hash:
            raise ValueError(f"{filename} contains a changed reproduction: {uid}")
        if uid in ids or content_hash in hashes:
            raise ValueError(f"{filename} contains a duplicate ID or image: {uid}")
        ids.add(uid)
        hashes.add(content_hash)
        loaded.append({**row, **entry, "id": uid, "source_sha256": content_hash})
    return sorted(loaded, key=lambda row: row["id"])


def artwork_prompt(row):
    prompt = (
        f"Create an original artwork. Subject: {row['subject']}. "
        f"Medium and presentation: {row['medium']}. "
        f"Formal constraints: {row['form']}. Render the artwork directly in a single image."
    )

    def word_sequence(value):
        return " ".join(re.findall(r"\w+", value.casefold()))

    described = word_sequence(" ".join(row[key] for key in ("subject", "medium", "form")))
    for label in ("artist", "title"):
        forbidden = word_sequence(row[label])
        if forbidden and f" {forbidden} " in f" {described} ":
            raise ValueError(f"{row['id']} has the {label} in its generation prompt.")
    return prompt


def read_artworks(folder, *, available=False):
    artworks = image_entries(
        folder, "artworks.json",
        ("image", "source", "movement", "title", "artist", "medium", "medium_group", "subject", "form"),
    )
    counts = Counter(art["movement"] for art in artworks)
    if not counts or counts.keys() - MOVEMENTS.keys():
        raise ValueError(f"Expected verified artworks from the six study movements. Found {dict(counts)}.")
    if not available and any(counts[movement] < 2 for movement in MOVEMENTS):
        raise ValueError(f"artworks.json needs at least two artworks per movement. Found {dict(counts)}.")
    for art in artworks:
        artwork_prompt(art)
    return artworks


def read_starters(folder):
    starters = image_entries(folder, "starters.json", ("image", "source", "title"))
    if len(starters) != 8:
        raise ValueError(f"starters.json needs 8 initial artworks. Found {len(starters)}.")
    return [{**row, **rule_set(row)} for row in starters]


def read_paradigms(folder):
    rows = read_json(folder / "paradigms.json")
    if len(rows) != 6 or len({slug(row["id"]) for row in rows}) != 6:
        raise ValueError("paradigms.json needs six unique initial paradigms.")
    return [{
        "id": row["id"],
        "title": clean_text(row.get("title"), "title"),
        "brief": clean_text(row.get("brief"), "brief"),
        **rule_set(row),
    } for row in rows]


def read_human_rules(folder, paradigms):
    rows = read_json(folder / "human_rules.json")
    original = {row["id"]: rule_set(row) for row in paradigms}
    selected, missing = {}, []
    for row in rows:
        name, slot = row["paradigm"], row["proposal"]
        if name not in original or type(slot) is not int or slot not in (1, 2) or (name, slot) in selected:
            raise ValueError(f"Invalid or repeated human rule entry: {name}/{slot}")
        selected[name, slot] = row
    expected = {(name, slot) for name in original for slot in (1, 2)}
    for name, slot in sorted(expected):
        row = selected.get((name, slot), {})
        try:
            revised = rule_set(row)
            author = clean_text(row.get("author_code"), "author_code")
            rationale = clean_text(row.get("rationale"), "rationale")
        except ValueError:
            missing.append(f"{name}/{slot}")
            continue
        initial = original[name]
        if revised["premise"] == initial["premise"] or revised["rules"] == initial["rules"]:
            raise ValueError(f"{name}/{slot} must revise the premise and its rules.")
        selected[name, slot] = {
            "paradigm": name, "proposal": slot, "author_code": author,
            "rationale": rationale, **revised,
        }
        if "source" in row:
            selected[name, slot]["source"] = clean_text(row["source"], "archive source")
    if missing:
        raise ValueError("Human rule changes are missing for " + ", ".join(missing))
    return selected


def read_human_archive(folder, paradigms):
    rows = image_entries(
        folder, "human_archive.json", ("image", "source", "title", "artist", "paradigm", "condition", "evidence"),
    )
    expected = {(item["id"], condition, slot)
                for item in paradigms for condition in ("fixed", "human-transformed") for slot in (1, 2)}
    found = {(item["paradigm"], item["condition"], item["slot"]) for item in rows}
    if found != expected or len(rows) != len(expected):
        raise ValueError("The historical archive needs two works for each paradigm and historical rule condition.")
    return rows


@contextmanager
def locked_run(path, settings=None):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as miss:
            raise ValueError(f"Another process is using {path}.") from miss
        yield Run(path, settings)


class Run:
    def __init__(self, path, settings):
        self.path = path
        config = path / "run.json"
        if config.exists():
            self.settings = read_json(config)
            if settings is not None and settings != self.settings:
                raise ValueError("Run settings differ. Choose a new --run directory.")
        elif settings is None:
            raise ValueError(f"No run metadata at {config}.")
        else:
            self.settings = settings
            write_json(config, self.settings)

    @property
    def seed(self):
        return self.settings["seed"]

    def bind_plan(self, experiment, value, *, append_artworks=False):
        path = self.path / "plans" / f"{experiment}.json"
        if path.exists():
            previous = read_json(path)
            if previous == value:
                return
            by_id = {row["id"]: row for row in value} if append_artworks else {}
            if not append_artworks or any(by_id.get(row["id"]) != row for row in previous):
                raise ValueError(f"{experiment} inputs have changed. Choose a new --run directory.")
        write_json(path, value)

    def records(self, experiment):
        if not (self.path / "plans" / f"{experiment}.json").exists():
            raise ValueError(f"No plan for {experiment} in {self.path}.")
        return [
            read_json(path) for path in sorted((self.path / "records").glob(f"{experiment}-*.json"))
        ]

    def image_path(self, row):
        return contained_path(self.path, row["image"])

    def image_hash(self, row):
        path = self.image_path(row)
        expected = row["sha256"]
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or modified artwork {path}.")
        return expected

    def artwork(self, uid, spec, create):
        record_path = self.path / "records" / f"{uid}.json"
        if record_path.exists():
            row = read_json(record_path)
            if row["spec"] != spec:
                raise ValueError(f"{uid} has different metadata in this run.")
            self.image_hash(row)
            return row
        image, measurement = create()
        relative = f"images/{uid}.png"
        path = self.path / relative
        save_image(path, image)
        row = {
            "id": uid, "image": relative, "sha256": digest(path),
            "spec": spec, "measurement": measurement,
        }
        write_json(record_path, row)
        print(f"Saved {uid}", flush=True)
        return row

    def text(self, uid, spec, create):
        path = self.path / "texts" / f"{uid}.json"
        if path.exists():
            row = read_json(path)
            if row["spec"] != spec:
                raise ValueError(f"{uid} has different text inputs in this run.")
            return row
        result, measurement = create()
        row = {"id": uid, "spec": spec, "result": result, "measurement": measurement}
        write_json(path, row)
        return row

    def import_art(self, uid, folder, row, kind):
        path = contained_path(folder, row["image"])
        if digest(path) != row["source_sha256"]:
            raise ValueError(f"Source image changed during the run: {path}")
        return self.artwork(uid, {**row, "kind": kind}, lambda: (image_rgb(path), None))
