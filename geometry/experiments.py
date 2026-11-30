from .study import (
    LOOP_CONDITIONS, PARADIGM_CONDITIONS, artwork_prompt, clean_text, read_artworks,
    read_human_archive, read_human_rules, read_json, read_paradigms, read_starters, rule_set, seed_for, slug,
)
import json


PILOT_PROMPTS = [
    "A horizontal linen panel covered in loose graphite loops and crossing amber washes, with pigment collecting at the edges.",
    "A shallow ceramic bowl on a dark shelf, split by reflected blue window light, made with thick matte oil paint.",
    "A floor arrangement of twelve raw gray clay tiles in pairs, with measured empty gaps and light from one high side window.",
    "An optical drawing from fine black parallel bands converging in two gentle waves on a warm white ground.",
    "A studio photograph of suspended paper strips, with a single vertical slit of orange daylight on the floor.",
    "An ink and acrylic triptych with broken musical staffs, scattered circles, and erasures on a muted purple ground.",
    "An aerial view of a salt flat marked by concentric arcs of dark pebbles and a narrow channel of cloudy water.",
    "A print collage of household packaging silhouettes cut from plain paper and arranged on a pale pink field.",
]
PILOT_RULES = {
    "premise": "The work is established by its visible arrangement in a single image.",
    "rules": ["Preserve the reference's medium cues.", "Keep three recognizable visual elements."],
}


def reference_spec(run, reference):
    if reference is None:
        return None
    return {"id": reference["id"], "sha256": run.image_hash(reference)}


def render(run, engine, uid, prompt, seed, reference=None, *, prompt_vectors=None, **details):
    model = run.settings.get("image_model", "flux")
    spec = {
        "kind": "generated", "model": run.settings["models"][model], "prompt": prompt,
        "seed": seed, "reference": reference_spec(run, reference), **details,
    }
    path = run.image_path(reference) if reference is not None else None
    return run.artwork(uid, spec, lambda: engine.render(spec, path, prompt_vectors))


def propose(run, engine, uid, instruction, seed, check, mock, reference=None, *, previous_run=None, **details):
    spec = {
        "model": run.settings["models"]["qwen"], "instruction": instruction, "seed": seed,
        "reference": reference_spec(run, reference), **details,
    }
    path = run.image_path(reference) if reference is not None else None
    if previous_run is not None:
        previous = read_json(previous_run / "texts" / f"{uid}.json")
        if previous["spec"] != spec:
            raise ValueError(f"{uid} does not match the source manifesto settings.")
        return run.text(uid, spec, lambda: (previous["result"], previous["measurement"]))
    return run.text(uid, spec, lambda: engine.proposal(spec, path, check, mock))


def edit_proposal(run, engine, uid, reference, rules, seed, may_transform):
    editor = "FLUX.2" if uid.startswith("pilot-") else "an image editing model"
    instruction = (
        f"Write one concrete prompt for {editor} to edit the supplied artwork. "
        "Specify visible changes, the elements to retain, and the resulting composition. "
        "Keep the edit substantive, and write the image prompt in English in no more than 60 words. "
        "Keep all other fields concise. "
        "Return one JSON object, without markdown. Current premise and rules: "
        + json.dumps(rules, ensure_ascii=False)
    )
    if may_transform:
        instruction += (
            ' You may retain the rules or change a fundamental premise to enable a different work. '
            'Use {"change": false, "rationale": "...", "prompt": "..."} to retain them. '
            'If you change them, use {"change": true, "premise": "...", "rules": ["..."], '
            '"rationale": "...", "prompt": "..."} and implement the revised rules in the prompt.'
        )
    else:
        instruction += ' Retain all current rules. Use {"prompt": "..."} and implement those rules.'

    def check(data):
        current = rules
        rationale = None
        if may_transform:
            if type(data.get("change")) is not bool:
                raise ValueError("change must be a boolean.")
            rationale = clean_text(data.get("rationale"), "rationale")
            if data["change"]:
                current = rule_set(data)
                if current["premise"] == rules["premise"] or current["rules"] == rules["rules"]:
                    raise ValueError("A declared change needs a revised premise and rules.")
        return {
            "prompt": clean_text(data.get("prompt"), "prompt"),
            "rule_before": rules, "rule_after": current, "rule_changed": current != rules,
            "rationale": rationale,
        }

    mock = {"prompt": "Retain the primary contours and vary the placement of repeated marks."}
    if may_transform:
        mock.update({
            "change": True, "premise": f"Fixture premise {seed}.",
            "rules": [f"Fixture rule {seed}."], "rationale": "Exercise rule propagation.",
        })
    return propose(run, engine, uid, instruction, seed, check, mock, reference,
                   rule_before=rules, may_transform=may_transform)


def pilot(run, engine):
    run.bind_plan("pilot", {"prompts": PILOT_PROMPTS, "rules": PILOT_RULES})
    sources = [
        render(run, engine, f"pilot-text-{slot:02}", prompt, seed_for(run.seed, "pilot", "text", slot),
               mode="text", slot=slot)
        for slot, prompt in enumerate(PILOT_PROMPTS, 1)
    ]
    edits = [
        edit_proposal(run, engine, f"pilot-edit-{slot:02}", source, PILOT_RULES,
                      seed_for(run.seed, "pilot", "edit-instruction", slot), may_transform=slot > 4)
        for slot, source in enumerate(sources, 1)
    ]
    for slot, (source, edit) in enumerate(zip(sources, edits, strict=True), 1):
        result = edit["result"]
        render(run, engine, f"pilot-edit-{slot:02}", result["prompt"],
               seed_for(run.seed, "pilot", "edit", slot), source,
               mode="edit", slot=slot, proposal=edit["id"],
               rule_before=result["rule_before"], rule_after=result["rule_after"],
               rule_changed=result["rule_changed"])


def prepared_vectors(run, engine, prompts, references=None, *, limit=None):
    model = run.settings.get("image_model", "flux")
    placement = "flux_placement" if model == "flux" else "qwen_image_placement"
    if run.settings["backend"] == "cuda" and run.settings[placement] == "split-text":
        pending = {uid: prompt for uid, prompt in prompts.items()
                   if not (run.path / "records" / f"{uid}.json").exists()}
        if limit is not None:
            pending = dict(list(pending.items())[:limit])
        if pending:
            paths = [run.image_path(references[uid]) for uid in pending] if references is not None else None
            return engine.prepare_prompts(pending.values(), references=paths)
    return None


def experiment_one(run, engine, inputs, *, available=False, text_plan=None):
    artworks = read_artworks(inputs, available=available) if text_plan is None else read_json(text_plan)
    ids = [slug(row["id"]) for row in artworks]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The experiment 1 plan needs unique artwork IDs.")
    run.bind_plan("exp1", artworks, append_artworks=True)
    prompts = {row["id"]: artwork_prompt(row) for row in artworks}
    vectors = prepared_vectors(run, engine, {f"exp1-ai-{uid}": prompt for uid, prompt in prompts.items()})
    for row in artworks:
        if text_plan is None:
            run.import_art(f"exp1-human-{row['id']}", inputs, row, "human")
        render(
            run, engine, f"exp1-ai-{row['id']}", prompts[row["id"]], seed_for(run.seed, "exp1", row["id"]),
            prompt_vectors=vectors,
            pair_id=row["id"], movement=row["movement"], medium_group=row["medium_group"],
            medium=row["medium"],
        )


def manifesto(run, engine, paradigm, condition, slot, rewrite, previous_run):
    initial = rule_set(paradigm)
    applied = rule_set(rewrite) if rewrite is not None else initial
    instruction = (
        "Develop one distinct artwork proposal for the given creative brief. "
        "Use English and keep the manifesto concise. Write an English prompt describing a visual "
        "realization for two image models. Each model will use the same prompt twice. "
        "Use no condition labels, creator names, or commentary about who wrote the rules. "
        "Return one JSON object, without markdown. "
        f"Brief: {paradigm['brief']}\nProposal number: {slot}\n"
        f"Initial rules: {json.dumps(initial, ensure_ascii=False)}\n"
    )
    if condition == "ai-transformed":
        instruction += (
            "Critique a fundamental assumption and specify a revised premise and concrete rules "
            "that permit an expression previously excluded. "
            'Use {"premise": "...", "rules": ["..."], "rationale": "...", "concept": "...", "prompt": "..."}.'
        )
    else:
        instruction += (
            "Implement the supplied rules verbatim as the governing rules. "
            f"Rules in force: {json.dumps(applied, ensure_ascii=False)}. "
            'Use {"rationale": "...", "concept": "...", "prompt": "..."}.'
        )

    def check(data):
        revised = applied
        if condition == "ai-transformed":
            revised = rule_set(data)
            if revised["premise"] == initial["premise"] or revised["rules"] == initial["rules"]:
                raise ValueError("Specify a revised premise and rules.")
        return {
            "initial": initial, "applied": revised,
            "rationale": rewrite["rationale"] if rewrite is not None else clean_text(data.get("rationale"), "rationale"),
            "concept": clean_text(data.get("concept"), "concept"),
            "prompt": clean_text(data.get("prompt"), "prompt"),
        }

    mock = {
        "premise": f"Alternate fixture premise {slot}.", "rules": ["Alternate fixture rule."],
        "rationale": "Fixture rationale.", "concept": "A field of repeated visible shapes.",
        "prompt": "Form a compact composition of repeated shapes with a high contrast palette.",
    }
    uid = f"exp2-{paradigm['id']}-{condition}-{slot}"
    archive = {"archive_source": rewrite["source"]} if rewrite is not None and "source" in rewrite else {}
    return propose(
        run, engine, uid, instruction, seed_for(run.seed, "exp2", "proposal", paradigm["id"], slot),
        check, mock, previous_run=previous_run, paradigm=paradigm["id"],
        paradigm_title=paradigm["title"], condition=condition, slot=slot,
        author_code=rewrite["author_code"] if rewrite else None, **archive,
    )


def experiment_two(
    run, engine, inputs, conditions=PARADIGM_CONDITIONS, *, manifestos_from=None, manifestos_only=False,
    max_new_images=None,
):
    if max_new_images is not None and max_new_images < 1:
        raise ValueError("The number of new images must be positive.")
    paradigms = read_paradigms(inputs)
    if (inputs / "human_archive.json").is_file():
        historical = read_human_archive(inputs, paradigms)
        run.bind_plan("archive2", historical)
        for work in historical:
            run.import_art(f"archive2-{work['id']}", inputs, work, "historical")
    human_rules = {}
    if "human-transformed" in conditions:
        human_rules = read_human_rules(inputs, paradigms)
        run.bind_plan("exp2-human", [human_rules[key] for key in sorted(human_rules)])
    run.bind_plan("exp2", paradigms)
    proposals = [
        manifesto(
            run, engine, paradigm, condition, slot,
            human_rules[(paradigm["id"], slot)] if condition == "human-transformed" else None,
            manifestos_from,
        )
        for paradigm in paradigms for condition in conditions for slot in (1, 2)
    ]
    if manifestos_only:
        return
    renders = [(f"{proposal['id']}-{replicate}", proposal, replicate)
               for proposal in proposals for replicate in (1, 2)]
    if max_new_images is not None:
        complete, pending = [], []
        for work in renders:
            target = complete if (run.path / "records" / f"{work[0]}.json").exists() else pending
            target.append(work)
        renders = complete + pending[:max_new_images]
    prompts = {uid: proposal["result"]["prompt"] for uid, proposal, _ in renders}
    vectors = prepared_vectors(run, engine, prompts)
    for uid, proposal, replicate in renders:
        data = proposal["spec"]
        render(
            run, engine, uid, prompts[uid],
            seed_for(run.seed, "exp2", "image", data["paradigm"], data["slot"], replicate),
            prompt_vectors=vectors,
            proposal=proposal["id"], paradigm=data["paradigm"], condition=data["condition"],
            slot=data["slot"], replicate=replicate,
        )


def prepare_starters(run, inputs):
    starters = read_starters(inputs)
    run.bind_plan("exp3", starters)
    return {
        row["id"]: run.import_art(f"exp3-start-{row['id']}", inputs, row, "starter")
        for row in starters
    }


def experiment_three(run, engine, inputs, *, through_generation=8, max_new_images=None):
    if max_new_images is not None and max_new_images < 1:
        raise ValueError("The number of new images must be positive.")
    initial = prepare_starters(run, inputs)
    previous = {}
    saved = 0
    for generation in range(1, through_generation + 1):
        work = []
        for path, starting in initial.items():
            starter = starting["spec"]
            for condition in LOOP_CONDITIONS:
                last = previous.get((path, condition), initial[path])
                reference = initial[path] if condition == "independent" else last
                rules = (
                    last["spec"]["rule_after"]
                    if condition == "transformational" and generation > 1
                    else rule_set(starter)
                )
                uid = f"exp3-{path}-{condition}-{generation:02}"
                proposal = edit_proposal(
                    run, engine, uid, reference, rules,
                    seed_for(run.seed, "exp3", "edit-instruction", path, generation),
                    may_transform=condition == "transformational",
                )
                work.append((path, condition, reference, proposal))
        vectors = prepared_vectors(
            run, engine, {proposal["id"]: proposal["result"]["prompt"] for _, _, _, proposal in work},
            {proposal["id"]: reference for _, _, reference, proposal in work},
            limit=max_new_images - saved if max_new_images is not None else None,
        )
        for path, condition, reference, proposal in work:
            result = proposal["result"]
            new_image = not (run.path / "records" / f"{proposal['id']}.json").exists()
            previous[(path, condition)] = render(
                run, engine, proposal["id"], result["prompt"],
                seed_for(run.seed, "exp3", "image", path, generation), reference,
                prompt_vectors=vectors,
                path_id=path, condition=condition, generation=generation, proposal=proposal["id"],
                rule_before=result["rule_before"], rule_after=result["rule_after"],
                rule_changed=result["rule_changed"],
            )
            if new_image:
                saved += 1
                if saved == max_new_images:
                    return
