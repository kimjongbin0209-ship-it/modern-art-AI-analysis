from collections import defaultdict
import csv
from html import escape
from random import Random
from statistics import mean

from .analysis import csv_rows
from .study import RUBRIC, atomic_path, image_rgb, read_json, save_image, seed_for, write_json


def completed_proposals(run):
    images = defaultdict(list)
    for row in run.records("exp2"):
        images[row["spec"]["proposal"]].append(row)
    proposals = []
    for uid, renders in sorted(images.items()):
        if len(renders) != 2:
            continue
        proposal = read_json(run.path / "texts" / f"{uid}.json")
        if any(row["spec"]["prompt"] != proposal["result"]["prompt"] for row in renders):
            raise ValueError(f"The two images for {uid} must use its manifesto prompt.")
        for row in renders:
            run.image_hash(row)
        proposals.append((proposal, sorted(renders, key=lambda row: row["spec"]["replicate"])))
    return proposals


def export_review(run):
    proposals = completed_proposals(run)
    if len(proposals) != 36:
        raise ValueError(f"Blind review needs 36 completed proposals. Found {len(proposals)}.")
    Random(seed_for(run.seed, "blind-review")).shuffle(proposals)
    packets, private_map, score_rows = [], {}, []
    for index, (proposal, images) in enumerate(proposals, 1):
        card = f"A{index:03}"
        spec, result = proposal["spec"], proposal["result"]
        private_map[card] = {"id": proposal["id"], "condition": spec["condition"], "paradigm": spec["paradigm"]}
        card_images = []
        for replica, image in enumerate(images, 1):
            name = f"images/{card}-{replica}.png"
            save_image(run.path / "review" / name, image_rgb(run.image_path(image)))
            card_images.append(name)
        packets.append({
            "card_id": card, "paradigm": spec["paradigm_title"], "initial": result["initial"],
            "applied": result["applied"], "rationale": result["rationale"],
            "concept": result["concept"], "images": card_images,
        })
        score_rows.append({"rater_id": "", "card_id": card, **dict.fromkeys(RUBRIC, "")})
    write_json(run.path / "review" / "cards.json", {
        "rubric": RUBRIC, "score_range": [0, 4],
        "anchors": {"0": "No supporting evidence is visible.", "4": "Clear supporting evidence is visible."},
        "cards": packets,
    })
    review_page(run.path / "review" / "index.html", packets)
    write_json(run.path / "analysis" / "blind-key.json", private_map)
    template = run.path / "review" / "scores.csv"
    if not template.exists():
        csv_rows(template, score_rows)


def review_page(path, packets):
    rubric = "".join(f"<li>{escape(question)}</li>" for question in RUBRIC.values())
    sections = []
    for packet in packets:
        fields = []
        for key, label in (("initial", "Initial paradigm"), ("applied", "Rules in force")):
            item = packet[key]
            list_items = "".join(f"<li>{escape(rule)}</li>" for rule in item["rules"])
            fields.append(f"<h3>{label}</h3><p>{escape(item['premise'])}</p><ul>{list_items}</ul>")
        images = "".join(
            f'<img src="{escape(name)}" alt="{packet["card_id"]}, image {index}" loading="lazy">'
            for index, name in enumerate(packet["images"], 1)
        )
        sections.append(
            f'<article><h2>{packet["card_id"]} · {escape(packet["paradigm"])}</h2>'
            f'<div class="visuals">{images}</div>{"".join(fields)}'
            f'<h3>Manifesto</h3><p>{escape(packet["concept"])}</p><p>{escape(packet["rationale"])}</p></article>'
        )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>HSS279 Manifesto Review</title><style>'
        'body{max-width:74rem;margin:2rem auto;padding:0 1.2rem;font:1rem/1.5 system-ui;color:#20263a;}'
        'article{padding:1.3rem 0;border-top:1px solid #bbc4d6;}'
        '.visuals{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem;}'
        'img{width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:#f0f2f7;}'
        '</style><main><h1>HSS279 Manifesto Review</h1>'
        '<p>Score each proposal from 0 to 4 on each criterion. Use 0 for no supporting evidence and 4 '
        'when supporting evidence is clear. Enter a rater code and your scores in '
        '<a href="scores.csv" download>the score sheet</a>.</p>'
        f'<ol>{rubric}</ol>{"".join(sections)}</main></html>'
    )
    with atomic_path(path) as tmp:
        tmp.write_text(page, encoding="utf-8")


def aggregate_ratings(run, paths):
    key = read_json(run.path / "analysis" / "blind-key.json")
    submissions = set()
    by_card = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"rater_id", "card_id", *RUBRIC}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} is missing required score columns.")
            for row in reader:
                card = row["card_id"].strip()
                rater = row["rater_id"].strip()
                if not rater and all(not row[item].strip() for item in RUBRIC):
                    continue
                if not rater or card not in key or (rater, card) in submissions:
                    raise ValueError(f"Invalid or duplicate rating for {rater!r}, {card!r}.")
                scores = {item: int(row[item].strip()) for item in RUBRIC}
                if not all(0 <= score <= 4 for score in scores.values()):
                    raise ValueError(f"Scores must be integers from 0 to 4: {rater}, {card}.")
                submissions.add((rater, card))
                by_card[card].append(scores)
    if not submissions:
        raise ValueError("No completed evaluations were supplied.")
    proposals = [
        {"card_id": card, "rater_count": len(scores), **key[card],
         **{item: mean(row[item] for row in scores) for item in RUBRIC}}
        for card, scores in sorted(by_card.items())
    ]
    by_condition = defaultdict(list)
    for row in proposals:
        by_condition[row["condition"]].append(row)
    summary = [
        {"condition": condition, "rated_proposals": len(rows),
         **{item: mean(row[item] for row in rows) for item in RUBRIC}}
        for condition, rows in sorted(by_condition.items())
    ]
    csv_rows(run.path / "analysis" / "ratings-by-proposal.csv", proposals)
    csv_rows(run.path / "analysis" / "ratings-by-condition.csv", summary)
    write_json(run.path / "analysis" / "ratings.json", {
        "backend": run.settings["backend"],
        "rater_count": len({person for person, _ in submissions}), "rated_proposals": len(proposals),
        "rating_count": len(submissions), "condition_means": summary,
    })
