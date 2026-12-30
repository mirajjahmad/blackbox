"""Paired full-vocabulary generation on the existing 50-ingredient pilot."""
import json
import random
from collections import Counter

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import generated_answers as pilot
import qwen_cv as cv

CELLS = ("training_canonical", "explicit_canonical", "explicit_random_1")
MODES = ("frozen", "adapted")
VALID = {"0", "1"}
DEST = pilot.DEST / "qwen-cardiac-eos-paired.json"


def load_pilot():
    path = pilot.OUTPUT / "inputs.json"
    records = pilot.sample(json.loads(path.read_text(encoding="utf8"))["records"])
    previous = json.loads((pilot.DEST / "qwen.json").read_text(encoding="utf8"))
    assert previous["inputs_sha256"] == cv.digest(path)
    assert (previous["model"], previous["revision"]) == (cv.MODEL, cv.REV)
    fields = ("ingredient_id", "fold", "label")
    identities = [tuple(r[k] for k in fields) for r in records]
    for condition in ("original", "explicit"):
        assert identities == [
            tuple(r[k] for k in fields) for r in previous["results"][condition]["rows"]
        ]
    assert len({r["ingredient_id"] for r in records}) == 50
    assert Counter(r["fold"] for r in records) == {fold: 10 for fold in cv.FOLDS}
    manifest = cv.rows(cv.BASELINE / "manifest.csv")
    data = cv.rows(cv.DATA / "provisional.csv")
    fingerprint = cv.rows(cv.BASELINE / "oof.csv")
    metadata = json.loads((cv.OUTPUT / "validation.json").read_text(encoding="utf8"))
    assert (metadata["model"], metadata["revision"], metadata["prompt"]) == (
        cv.MODEL, cv.REV, cv.PROMPT
    )
    assert cv.digest(cv.BASELINE / "manifest.csv") == metadata["manifest_sha256"]
    assert cv.digest(cv.BASELINE / "oof.csv") == metadata["fingerprint_oof_sha256"]
    assert cv.digest(cv.DATA / "provisional.csv") == metadata["data_sha256"]
    for fold in cv.FOLDS:
        predictions = cv.rows(cv.OUTPUT / f"fold-{fold}" / "predictions.csv")
        assert predictions.keys() == {key for key, row in manifest.items() if int(row["fold"]) == fold}
        for key, prediction in predictions.items():
            assert int(prediction["fold"]) == fold and prediction["label"] == manifest[key]["label"]
    for row in records:
        key = row["ingredient_id"]
        assert row["label"] in (0, 1)
        assert str(row["label"]) == manifest[key]["label"] == data[key]["label"] == fingerprint[key]["label"]
        assert str(row["fold"]) == manifest[key]["fold"] == fingerprint[key]["fold"]
        assert row["inputs"]["canonical"] == data[key]["canonical_smiles"]
        assert row["inputs"]["random_1"] != row["inputs"]["canonical"]
        row["fingerprint_p1"] = float(fingerprint[key]["probability"])
    return records, metadata["label_ids"], cv.digest(path)


def render(tokenizer, row, cell, label_ids):
    view = "random_1" if cell == "explicit_random_1" else "canonical"
    smiles = row["inputs"][view]
    if cell == "training_canonical":
        messages = cv.prompt_messages(smiles)
    else:
        content = pilot.PROMPT.format(source="SMILES", value=smiles)
        content += "\nRespond with exactly one digit (0 or 1) and nothing else."
        messages = [{"role": "user", "content": content}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    for label, token_id in enumerate(label_ids):
        assert tokenizer.encode(prompt + str(label), add_special_tokens=False) == ids + [token_id]
    return torch.tensor([ids], device="cuda")


@torch.inference_mode()
def generate(model, tokenizer, ids, stops):
    output = model.generate(
        ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
        max_new_tokens=8, pad_token_id=stops[0],
    )
    tokens = output[0, ids.shape[1]:].tolist()
    stopped = tokens[-1] in stops
    answer = tokenizer.decode(tokens[:-1] if stopped else tokens)
    status = answer.strip() if answer.strip() in VALID else "invalid"
    return dict(status=status if stopped else "limit", text=answer, tokens=tokens)


def score(rows, predict):
    recalls = {}
    for label in (0, 1):
        group = [r for r in rows if r["label"] == label]
        recalls[str(label)] = sum(predict(r) == label for r in group) / len(group) if group else None
    values = list(recalls.values())
    return dict(balanced_accuracy=sum(values) / 2 if None not in values else None, recall=recalls)


def compare(rows, predict):
    """Resample within true class and preserve all predictions for each ingredient."""
    scores = {name: score(rows, fn) for name, fn in predict.items()}
    labels = Counter(r["label"] for r in rows)
    result = dict(n=len(rows), labels=labels, scores=scores)
    if len(labels) < 2:
        return result
    groups = [[r for r in rows if r["label"] == label] for label in (0, 1)]
    rng = random.Random(cv.SEED)
    intervals = {name: [] for name in predict}
    intervals.update({f"adapted_minus_{name}": [] for name in predict if name != "adapted"})
    for _ in range(5000):
        sample = [row for group in groups for row in rng.choices(group, k=len(group))]
        values = {name: score(sample, fn)["balanced_accuracy"] for name, fn in predict.items()}
        for name, value in values.items():
            intervals[name].append(value)
            if name != "adapted":
                intervals[f"adapted_minus_{name}"].append(values["adapted"] - value)
    result["bootstrap_95"] = {name: [sorted(values)[124], sorted(values)[4874]]
                              for name, values in intervals.items()}
    return result


def summarize(records):
    constant = lambda _: 1
    fingerprint = lambda row: int(row["fingerprint_p1"] >= 0.5)
    comparisons = {}
    for cell in CELLS:
        def status(row, mode):
            return row[cell][mode]["status"]

        paired = [r for r in records if all(status(r, mode) in VALID for mode in MODES)]
        comparisons[cell] = dict(
            counts={mode: Counter(status(r, mode) for r in records) for mode in MODES},
            paired=compare(paired, {
                "frozen": lambda r: int(status(r, "frozen")),
                "adapted": lambda r: int(status(r, "adapted")),
                "constant": constant, "fingerprint": fingerprint,
            }),
        )
    traversal = {}
    for mode in MODES:
        pairs = [(r["explicit_canonical"][mode]["status"], r["explicit_random_1"][mode]["status"])
                 for r in records]
        valid = [(a, b) for a, b in pairs if a in VALID and b in VALID]
        traversal[mode] = dict(n=len(valid), flips=sum(a != b for a, b in valid))
    return dict(
        labels=Counter(r["label"] for r in records),
        full_pilot={
            "constant": score(records, constant),
            "fingerprint": score(records, fingerprint),
            "fingerprint_predicted": Counter(fingerprint(r) for r in records),
        },
        comparisons=comparisons, explicit_traversal=traversal,
    )


def main():
    records, label_ids, inputs_hash = load_pilot()
    tokenizer = AutoTokenizer.from_pretrained(cv.MODEL, **cv.SOURCE)
    assert [tokenizer.encode(str(i), add_special_tokens=False) for i in (0, 1)] == [
        [token] for token in label_ids
    ]
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cv.MODEL, **cv.SOURCE, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", quantization_config=quant,
    ).eval()
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    adapters = {}
    for fold in cv.FOLDS:
        name = f"fold-{fold}"
        path = cv.OUTPUT / name / "adapter"
        checkpoint = path / "adapter_model.safetensors"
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
        assert model.active_adapters == [name]
        expected = load_file(checkpoint)
        actual = get_peft_model_state_dict(model, adapter_name=name)
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[key].cpu(), value.to(actual[key].dtype))
                   for key, value in expected.items())
        assert any(torch.count_nonzero(value) for key, value in expected.items() if ".lora_B." in key)
        adapters[name] = cv.digest(checkpoint)
        cv.report("verified_adapter", fold=fold, sha256=adapters[name])
        for row in (r for r in records if r["fold"] == fold):
            for cell in CELLS:
                ids = render(tokenizer, row, cell, label_ids)
                with model.disable_adapter():
                    frozen = generate(model, tokenizer, ids, stops)
                adapted = generate(model, tokenizer, ids, stops)
                row[cell] = dict(frozen=frozen, adapted=adapted)
        cv.report("generated_fold", fold=fold, completions=60)
    summary = summarize(records)
    cv.write_json(DEST, dict(
        model=cv.MODEL, revision=cv.REV, inputs_sha256=inputs_hash, label_ids=label_ids,
        adapters=adapters, rows=records, summary=summary,
    ))
    cv.report("complete", artifact=str(DEST), **summary)


if __name__ == "__main__":
    main()
