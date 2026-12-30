"""Compare greedy explicit-canonical answers on the fixed 50-drug pilot."""

import argparse
from collections import Counter
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import qwen_cv as cv
import qwen_paired_generation as paired

CELL = "explicit_canonical"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def adapter_path(root, fold):
    return root / f"fold-{fold}" / "adapter"


def checkpoint_hash(root, fold):
    return cv.digest(adapter_path(root, fold) / "adapter_model.safetensors")


def generate(records, label_ids, root):
    tokenizer = AutoTokenizer.from_pretrained(cv.MODEL, **cv.SOURCE)
    model = AutoModelForCausalLM.from_pretrained(
        cv.MODEL, **cv.SOURCE, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    answers = {}
    for fold in cv.FOLDS:
        name = f"fold-{fold}"
        path = adapter_path(root, fold)
        if fold == cv.FOLDS[0]:
            model = PeftModel.from_pretrained(model, path, adapter_name=name, local_files_only=True)
        else:
            model.load_adapter(path, adapter_name=name, local_files_only=True)
        model.set_adapter(name)
        model.requires_grad_(False)
        model.eval()
        config = model.peft_config[name]
        assert (config.base_model_name_or_path, config.revision) == (cv.MODEL, cv.REV)
        assert config.target_modules == {"q_proj", "v_proj"} and config.r == 16
        for row in records:
            if row["fold"] == fold:
                ids = paired.render(tokenizer, row, CELL, label_ids)
                answers[row["ingredient_id"]] = paired.generate(model, tokenizer, ids, stops)
        cv.report("generated_fold", fold=fold, root=str(root))
    return answers


def summarize(records):
    def prediction(row, setting):
        return int(row[setting]["status"])

    settings = ("natural", "balanced")
    coverage = {}
    valid_sets = {}
    for setting in settings:
        counts = Counter(row[setting]["status"] for row in records)
        valid = [row for row in records if row[setting]["status"] in paired.VALID]
        valid_sets[setting] = {row["ingredient_id"] for row in valid}
        coverage[setting] = dict(n=len(valid), total=len(records), fraction=len(valid) / len(records),
                                 statuses=counts, valid_labels=Counter(row["label"] for row in valid),
                                 constant=len({row[setting]["status"] for row in valid}) == 1)
    matched = [row for row in records if row["ingredient_id"] in
               valid_sets["natural"] & valid_sets["balanced"]]
    scores = {setting: paired.score(matched, lambda row: prediction(row, setting))
              for setting in settings}
    constants = {str(label): dict(full=paired.score(records, lambda _: label),
                                  matched=paired.score(matched, lambda _: label))
                 for label in (0, 1)}
    return dict(coverage=coverage, matched=dict(n=len(matched), labels=Counter(r["label"] for r in matched),
                scores=scores, disagreements=sum(prediction(r, "natural") != prediction(r, "balanced")
                                                 for r in matched)), constants=constants)


def compare_seeds(first, second):
    fields = ("ingredient_id", "label", "fold")
    keys = ("natural_5070", "balanced_5070", "natural_5071", "balanced_5071")
    matched = []
    for left, right in zip(first, second, strict=True):
        assert all(left[field] == right[field] for field in fields)
        answers = {f"{setting}_{seed}": row[setting]["status"]
                   for seed, row in ((5070, left), (5071, right))
                   for setting in ("natural", "balanced")}
        if all(answer in paired.VALID for answer in answers.values()):
            matched.append(dict(label=left["label"], **answers))
    scores = {key: paired.score(matched, lambda row: int(row[key]))
              for key in keys}
    flips = {setting: sum(row[f"{setting}_5070"] != row[f"{setting}_5071"] for row in matched)
             for setting in ("natural", "balanced")}
    return dict(n=len(matched), labels=Counter(r["label"] for r in matched), scores=scores, flips=flips)


def pooled_scores(root, metadata):
    rows = list(cv.rows(root / "predictions.csv").values())
    assert len(rows) == metadata["n"]
    for row in rows:
        row["label"] = int(row["label"])
    correct = paired.score(rows, lambda row: int(float(row["adapted_p1"]) >= 0.5))
    return dict(**metadata["pooled"]["adapted"], threshold=0.5, thresholded=correct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(5070, 5071))
    args = parser.parse_args()
    natural = cv.OUTPUT if args.seed == 5070 else cv.OUTPUT.with_name(f"qwen-cardiac-eos-natural-{args.seed}")
    balanced = cv.OUTPUT.with_name(f"qwen-cardiac-eos-balanced-{args.seed}")
    destination = balanced / "paired-explicit-generation.json"
    if destination.exists():
        raise SystemExit(f"Completed output already exists at {destination}")
    records, label_ids, inputs_hash = paired.load_pilot()
    summaries = {"natural": read_json(natural / "metrics.json"),
                 "balanced": read_json(balanced / "metrics.json")}
    adapters = {}
    for setting, root in (("natural", natural), ("balanced", balanced)):
        metadata = summaries[setting]
        assert metadata["seed"] == args.seed and metadata["prompt"] == cv.PROMPT
        assert metadata["manifest_sha256"] == cv.digest(cv.BASELINE / "manifest.csv")
        assert metadata["predictions_sha256"] == cv.digest(root / "predictions.csv")
        adapters[setting] = {f"fold-{fold}": checkpoint_hash(root, fold) for fold in cv.FOLDS}
        if setting == "natural" and args.seed == 5070:
            prior = read_json(paired.DEST)
            assert prior["inputs_sha256"] == inputs_hash and prior["adapters"] == adapters[setting]
            assert [r["ingredient_id"] for r in prior["rows"]] == [r["ingredient_id"] for r in records]
            answers = {r["ingredient_id"]: r[CELL]["adapted"] for r in prior["rows"]}
        else:
            answers = generate(records, label_ids, root)
            torch.cuda.empty_cache()
        for row in records:
            row[setting] = answers[row["ingredient_id"]]
    summary = summarize(records)
    summary["pooled_two_digit_scores"] = {
        name: pooled_scores(root, summaries[name])
        for name, root in (("natural", natural), ("balanced", balanced))
    }
    if args.seed == 5071:
        first = read_json(destination.parent.with_name("qwen-cardiac-eos-balanced-5070") / destination.name)
        assert first["inputs_sha256"] == inputs_hash
        summary["matched_across_seeds"] = compare_seeds(first["rows"], records)
    cv.write_json(destination, dict(seed=args.seed, model=cv.MODEL, revision=cv.REV, prompt_cell=CELL,
                  inputs_sha256=inputs_hash, adapters=adapters, rows=records, summary=summary))
    cv.report("complete", artifact=str(destination), summary=summary)


if __name__ == "__main__":
    main()
