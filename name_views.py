"""Prepare inputs, extract frozen representations, and fit out-of-fold probes.

Run prepare and fit with the repository Python. Run embed once per model
with the CUDA Python from the multi-model invariance experiment.
For the optional WHO cohort, pass --who-masks with the curated masks.csv to
prepare, and use a separate --output directory for all three stages.
"""

import argparse
import csv
import json
import random
import string
from collections import Counter
from pathlib import Path

from multi_model_invariance import CACHE, MAX_TOKENS, MODELS, SEED, weighted_auc
from qwen_input_diagnostics import DATA, MANIFEST, ROOT, generic_name, index, read_csv, read_json, sha256, write_json

OUTPUT = ROOT / "runs/name-views"
CORE = ("canonical", "generic", "anonymous", "drop_last_four", "drop_first_four")
VIEWS = (*CORE, "brand")
WHO_VIEWS = ("generic", "who_stem_removed", "who_length_control")
REGULARIZATION_C = 0.01
BOOTSTRAPS = 5000


def trim_letters(name, remove_first):
    letters = [position for position, char in enumerate(name) if char.isalpha()]
    if len(letters) <= 4:
        return None
    removed = set(letters[:4] if remove_first else letters[-4:])
    return "".join(char for position, char in enumerate(name) if position not in removed).strip()


def prepare(output):
    data_path = DATA / "provisional.csv"
    provenance_path = DATA / "provenance.jsonl"
    data, manifest = map(read_csv, (data_path, MANIFEST))
    with provenance_path.open(encoding="utf-8") as stream:
        provenance = index(row for line in stream if (row := json.loads(line))["disposition"] == "included")
    if len(data) != 888 or data.keys() != manifest.keys() or data.keys() != provenance.keys():
        raise ValueError("Expected the same 888 ingredients in the data, provenance and manifest")

    rng = random.Random(SEED)
    records = []
    group_folds = {}
    for key in sorted(data):
        canonical = data[key]["canonical_smiles"]
        source = provenance[key]
        fda = source["fda"]
        label = int(data[key]["label"])
        fold = int(manifest[key]["fold"])
        group = manifest[key]["group_id"]
        if (not canonical or canonical != source["canonical_smiles"] or label not in (0, 1)
                or label != int(manifest[key]["label"]) or label != fda["binary_label"]):
            raise ValueError(f"Data/manifest/provenance mismatch for {key}")
        if not group or group_folds.setdefault(group, fold) != fold:
            raise ValueError(f"Invalid group/fold linkage for {key}")

        name, reason = generic_name(fda)
        brand = fda["raw"]["Trade Name"]
        if not isinstance(brand, str) or brand.strip().casefold() in ("", "na", "n/a", "none", "-", "–", "—"):
            brand, brand_reason = None, "missing_trade_name"
        elif not brand.strip().isprintable():
            brand, brand_reason = None, "invalid_trade_name"
        else:
            brand, brand_reason = brand.strip(), None
        inputs = dict(canonical=canonical, generic=name,
                      anonymous="".join(rng.choices(string.ascii_lowercase + string.digits, k=12)),
                      drop_last_four=trim_letters(name, False) if name else None,
                      drop_first_four=trim_letters(name, True) if name else None, brand=brand)
        reasons = dict(generic=reason, brand=brand_reason,
                       drop_last_four=reason or "at_most_four_letters",
                       drop_first_four=reason or "at_most_four_letters")
        records.append(dict(ingredient_id=key, label=label, group_id=group, fold=fold,
                            fda_row_id=fda["row_id"], inputs=inputs,
                            exclusions={view: reasons[view] for view in VIEWS if inputs[view] is None}))
    if len({record["inputs"]["anonymous"] for record in records}) != len(records):
        raise ValueError("Anonymous identifier collision")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "inputs.json", dict(records=records, seed=SEED, sources={
        str(path.relative_to(ROOT)): sha256(path) for path in (data_path, provenance_path, MANIFEST)
    }))


def prepare_who(output, masks_path):
    """Build a separate cohort from the benchmark's curated stem evidence."""
    prepared = read_json(OUTPUT / "inputs.json")
    masks = read_csv(masks_path)
    if set(masks) != {row["ingredient_id"] for row in prepared["records"]}:
        raise ValueError("Stem evidence and primary cohort have different identities")
    eligible = []
    exclusions = Counter()
    for row in prepared["records"]:
        mask = masks[row["ingredient_id"]]
        name = row["inputs"]["generic"]
        if (mask["fda_row_id"] != row["fda_row_id"] or mask["full_generic"] != (name or "")
                or int(mask["fold"]) != row["fold"] or int(mask["label"]) != row["label"]
                or mask["group_id"] != row["group_id"]):
            raise ValueError(f"Stem evidence linkage mismatch for {row['ingredient_id']}")
        if mask["status"] != "eligible":
            exclusions[mask["status"]] += 1
            continue
        if not any(source.startswith("WHO 2024 ") for source in mask["source"].split("; ")):
            exclusions["selected_stem_without_who_evidence"] += 1
            continue
        stem = mask["stem"]
        if not stem or len(stem) >= len(name) or not name.casefold().endswith(stem.casefold()):
            raise ValueError(f"Invalid confirmed stem for {row['ingredient_id']}")
        eligible.append(dict(row, inputs=dict(zip(
            WHO_VIEWS, (name, name[:-len(stem)], name[len(stem):]), strict=True)), exclusions={}))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "inputs.json", dict(records=eligible, who_exclusions=exclusions,
        sources={str(masks_path): sha256(masks_path), str(OUTPUT / "inputs.json"): sha256(OUTPUT / "inputs.json")}))


def embed(output, family, batch_size):
    import bitsandbytes
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    model_id, revision, _, _ = MODELS[family]
    source = dict(revision=revision, cache_dir=CACHE, local_files_only=True)
    records = read_json(output / "inputs.json")["records"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, **source)
    special = set(tokenizer.all_special_ids)
    audit, jobs = [], []
    for row in records:
        for view, value in row["inputs"].items():
            entry = dict(ingredient_id=row["ingredient_id"], view=view, original_tokens=None,
                         used_tokens=None, truncated=False, exclusion=row["exclusions"].get(view))
            audit.append(entry)
            if value is None:
                continue
            ids = tokenizer.encode(value, add_special_tokens=False)
            limited = ids[:MAX_TOKENS]
            entry.update(original_tokens=len(ids), used_tokens=sum(token not in special for token in limited),
                         truncated=len(ids) > MAX_TOKENS)
            if entry["used_tokens"]:
                jobs.append((len(audit) - 1, limited))
            else:
                entry["exclusion"] = "no_content_tokens"

    print(f"{family}: {len(jobs)} inputs", flush=True)
    torch.manual_seed(SEED)
    model = AutoModel.from_pretrained(
        model_id, **source, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    )
    model.eval().requires_grad_(False)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    jobs.sort(key=lambda job: len(job[1]))
    vectors = np.zeros((len(audit), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            width = len(batch[-1][1])
            indices, ids = zip(*batch, strict=True)
            tokens = torch.tensor([row + [pad] * (width - len(row)) for row in ids], device="cuda")
            attention = torch.arange(width, device="cuda") < torch.tensor(
                [len(row) for row in ids], device="cuda")[:, None]
            pool = attention.clone()
            for token in special:
                pool &= tokens != token
            hidden = model(input_ids=tokens, attention_mask=attention, use_cache=False).last_hidden_state
            pooled = hidden.float().masked_fill(~pool.unsqueeze(-1), 0).sum(dim=1) / pool.sum(dim=1, keepdim=True)
            vectors[list(indices)] = pooled.cpu().numpy()
            if start // batch_size % 40 == 0:
                print(f"{family}: {min(start + batch_size, len(jobs))}/{len(jobs)}", flush=True)

    if not np.isfinite(vectors).all():
        raise ValueError(f"Nonfinite hidden state for {family}")
    path = output / f"{family}.npz"
    np.savez(path, vectors=vectors)
    write_json(output / f"{family}.json", dict(
        audit=audit, model=model_id, revision=revision, gpu=torch.cuda.get_device_name(),
        inputs_sha256=sha256(output / "inputs.json"), embeddings_sha256=sha256(path),
        max_tokens=MAX_TOKENS, quantization="double-quantized NF4 with BF16 compute",
        pooling="raw inputs, mean of last hidden state over nonspecial nonpadding tokens",
        torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
    ))


def probe(records, vectors):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = np.array([row["label"] for row in records])
    folds = np.array([row["fold"] for row in records])
    probabilities = np.full(len(labels), np.nan)
    for fold in np.unique(folds):
        test = folds == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=REGULARIZATION_C, solver="liblinear", max_iter=2000, random_state=SEED))
        model.fit(vectors[~test], labels[~test])
        probabilities[test] = model.predict_proba(vectors[test])[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid out-of-fold predictions")
    return probabilities


def compare(records, predictions, views, reference):
    import numpy as np

    ids = [row["ingredient_id"] for row in records]
    labels = np.array([row["label"] for row in records])
    groups, inverse = np.unique([row["group_id"] for row in records], return_inverse=True)
    draws = np.random.default_rng(SEED).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=BOOTSTRAPS)
    weights = np.vstack([np.ones(len(records)), draws[:, inverse]])
    aucs = {view: weighted_auc(labels, np.array([predictions[view][key] for key in ids]), weights)
            for view in views}

    def interval(values):
        samples = values[1:][np.isfinite(values[1:])]
        return dict(estimate=float(values[0]), ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
                    valid_draws=len(samples))

    result = dict(n=len(ids), positives=int(labels.sum()), groups=len(groups), reference=reference, views={
        view: dict(auroc=interval(auc), delta=interval(auc - aucs[reference])) for view, auc in aucs.items()
    })
    for removed, control in (("drop_last_four", "drop_first_four"), ("who_stem_removed", "who_length_control")):
        if removed in aucs and control in aucs:
            result[f"{removed}_minus_{control}"] = interval(aucs[removed] - aucs[control])
    return result


def fit(output):
    import numpy as np
    import sklearn

    input_path = output / "inputs.json"
    prepared = read_json(input_path)
    records = prepared["records"]
    who = "who_exclusions" in prepared
    views = WHO_VIEWS if who else VIEWS
    indexed = index(records)
    available, audits = {}, {}
    for family in MODELS:
        path = output / f"{family}.npz"
        metadata = read_json(output / f"{family}.json")
        if metadata["inputs_sha256"] != sha256(input_path) or metadata["embeddings_sha256"] != sha256(path):
            raise ValueError(f"Artifact linkage check failed for {family}")
        audit = metadata["audit"]
        pairs = {(row["ingredient_id"], row["view"]) for row in audit}
        if len(pairs) != len(audit) or pairs != {(key, view) for key in indexed for view in views}:
            raise ValueError(f"Incomplete input audit for {family}")
        available[family] = {view: {} for view in views}
        for position, row in enumerate(audit):
            if not row["exclusion"]:
                available[family][row["view"]][row["ingredient_id"]] = position
        audits[family] = {view: dict(
            exclusions=dict(Counter(row["exclusion"] for row in audit if row["view"] == view and row["exclusion"])),
            truncated=sum(row["truncated"] for row in audit if row["view"] == view),
        ) for view in views}

    def common(views):
        return sorted(set.intersection(*(set(available[family][view]) for family in MODELS for view in views)))

    core_views = WHO_VIEWS if who else CORE
    core_ids = common(core_views)
    brand_ids = [] if who else common(("brand", "generic"))
    distinct_brand_ids = [
        key for key in brand_ids
        if indexed[key]["inputs"]["brand"].casefold() != indexed[key]["inputs"]["generic"].casefold()
    ]
    canonical_ids = [] if who else common(("canonical",))
    tasks = {view: (view, core_ids) for view in core_views}
    comparisons = {"core": (core_ids, core_views, "generic")}
    if not who:
        tasks.update(brand=("brand", brand_ids), generic_brand_matched=("generic", brand_ids),
                     brand_distinct=("brand", distinct_brand_ids),
                     generic_distinct_brand_matched=("generic", distinct_brand_ids))
        comparisons.update(
            brand=(brand_ids, ("brand", "generic_brand_matched"), "generic_brand_matched"),
            brand_distinct=(distinct_brand_ids, ("brand_distinct", "generic_distinct_brand_matched"),
                            "generic_distinct_brand_matched"),
        )
        if canonical_ids != core_ids:
            tasks["canonical_all"] = ("canonical", canonical_ids)
            comparisons["canonical_all"] = (canonical_ids, ("canonical_all",), "canonical_all")
    results, rows = {}, []
    for family in MODELS:
        with np.load(output / f"{family}.npz") as archive:
            vectors = archive["vectors"]
        predictions = {}
        for scored_view, (input_view, ids) in tasks.items():
            cohort = [indexed[key] for key in ids]
            positions = [available[family][input_view][key] for key in ids]
            values = probe(cohort, vectors[positions])
            predictions[scored_view] = dict(zip(ids, values, strict=True))
            rows.extend(dict(ingredient_id=row["ingredient_id"], fold=row["fold"], label=row["label"],
                             model=family, view=scored_view, probability=value)
                        for row, value in zip(cohort, values, strict=True))
        results[family] = {name: compare([indexed[key] for key in ids], predictions, compared, reference)
                           for name, (ids, compared, reference) in comparisons.items()}
    path = output / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("ingredient_id", "fold", "label", "model", "view", "probability"))
        writer.writeheader()
        writer.writerows(rows)
    cohort_audit = (dict(who_exclusions=prepared["who_exclusions"]) if who
                    else dict(brand_equal_to_generic=len(brand_ids) - len(distinct_brand_ids)))
    write_json(output / "metrics.json", dict(
        models=results, input_audit=audits, predictions_sha256=sha256(path), sklearn=sklearn.__version__,
        probe=dict(C=REGULARIZATION_C, standardization="fit on training folds only", penalty="L2"),
        bootstrap=dict(unit="chemical group", draws=BOOTSTRAPS, seed=SEED, paired=True, refits=False),
        **cohort_audit,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "embed", "fit"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--who-masks", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.who_masks:
            if args.output.resolve() == OUTPUT.resolve():
                parser.error("WHO stem masking requires a separate --output directory")
            prepare_who(args.output, args.who_masks)
        else:
            prepare(args.output)
    elif args.stage == "embed":
        if not args.model or args.batch_size < 1:
            parser.error("embed requires --model and a positive batch size")
        embed(args.output, args.model, args.batch_size)
    else:
        fit(args.output)


if __name__ == "__main__":
    main()
