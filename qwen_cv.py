import csv
import hashlib
import json
import math
import argparse
import gc
from tempfile import gettempdir
import random
from collections import defaultdict
from pathlib import Path

import bitsandbytes as bnb
import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).parent
SMOKE = Path(gettempdir()) / "rtx5070-qlora-smoke"
BASELINE = ROOT / "runs/provisional"
DATA = ROOT / "data/provisional"
OUTPUT = ROOT / "runs/qwen-cardiac-eos"
MODEL = "Qwen/Qwen3-4B"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
SOURCE = dict(revision=REV, cache_dir=SMOKE / "hf-cache", local_files_only=True)
FOLDS = (1, 2, 3, 4, 5)
MAX_TOKENS = 1024
PROMPT = (
    "Classify FDA drug-induced cardiotoxicity concern from the canonical SMILES. "
    "Reply with 1 for concern or 0 for no concern.\n{smiles}"
)
SEED = 5070

def report(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)

def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    indexed = {row["ingredient_id"]: row for row in data}
    assert len(indexed) == len(data)
    return indexed

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(labels, scores):
    groups = defaultdict(list)
    for label, score in zip(labels, scores, strict=True):
        assert 0 <= score <= 1
        groups[score].append(label)
    positives = sum(labels)
    negatives = len(labels) - positives
    tp = fp = ap = auc = 0
    for score in sorted(groups, reverse=True):
        labels_at_score = groups[score]
        p = sum(labels_at_score)
        n = len(labels_at_score) - p
        auc += p * (negatives - fp - n / 2)
        tp += p
        fp += n
        ap += p / positives * tp / (tp + fp)
    return dict(average_precision=ap, auroc=auc / (positives * negatives),
                brier=sum((y - s)**2 for y, s in zip(labels, scores)) / len(labels),
                prevalence=positives / len(labels), n=len(labels))

def prompt_messages(smiles):
    return [{"role": "user", "content": PROMPT.format(smiles=smiles)}]


def check_metrics(actual, expected):
    assert all(math.isclose(value, expected[key], abs_tol=1e-12)
               for key, value in actual.items())


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def validate():
    baseline = json.loads((BASELINE / "metrics.json").read_text())
    audit = json.loads((DATA / "audit.json").read_text())
    for folder, metadata in [(BASELINE, baseline), (DATA, audit)]:
        for name, expected in metadata["artifact_sha256"].items():
            assert digest(folder / name) == expected, name
    assert digest(DATA / "provisional.csv") == baseline["input_sha256"]
    manifest = rows(BASELINE / "manifest.csv")
    oof = rows(BASELINE / "oof.csv")
    data = rows(DATA / "provisional.csv")
    assert manifest.keys() == oof.keys() == data.keys()
    assert len(data) == audit["dispositions"]["included"] == 888
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **SOURCE)
    end_id = tokenizer.eos_token_id
    if tokenizer.encode("<|im_end|>", add_special_tokens=False) != [end_id]:
        raise ValueError("Unexpected Qwen assistant terminator")
    tokens = [tokenizer.encode(str(label), add_special_tokens=False) for label in range(2)]
    assert all(len(token) == 1 for token in tokens) and tokens[0] != tokens[1]
    by_fold = {fold: [] for fold in FOLDS}
    groups = {}
    for key, row in manifest.items():
        label = row["label"]
        fold = int(row["fold"])
        assert key and label in ("0", "1") and label == data[key]["label"] == oof[key]["label"]
        assert row["fold"] == oof[key]["fold"]
        assert row["group_id"] and groups.setdefault(row["group_id"], fold) == fold
        smiles = data[key]["canonical_smiles"]
        assert smiles and not any(c.isspace() for c in smiles)
        prompt = tokenizer.apply_chat_template(
            prompt_messages(smiles), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        assert prompt.endswith("<think>\n\n</think>\n\n")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert len(ids) + 2 <= MAX_TOKENS, (key, len(ids) + 2)
        for y, token in enumerate(tokens):
            assert tokenizer.encode(prompt + str(y) + tokenizer.eos_token,
                                    add_special_tokens=False) == ids + token + [end_id]
        by_fold[fold].append((key, int(label), ids, float(oof[key]["probability"])))
    for fold, records in by_fold.items():
        expected = next(row for row in baseline["folds"] if row["fold"] == fold)
        check_metrics(metrics([r[1] for r in records], [r[3] for r in records]), expected)
    metadata = dict(
        model=MODEL, revision=REV, seed=SEED, manifest_seed=baseline["seed"],
        manifest_sha256=digest(BASELINE / "manifest.csv"),
        fingerprint_oof_sha256=digest(BASELINE / "oof.csv"),
        data_sha256=baseline["input_sha256"],
        prompt=PROMPT, rendered_prompt_example=tokenizer.apply_chat_template(
            prompt_messages("CCO"), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        ),
        n=len(data), fold_sizes={fold: len(records) for fold, records in by_fold.items()},
        max_tokens=MAX_TOKENS, max_tokens_including_label=max(
            len(r[2]) + 1 for records in by_fold.values() for r in records
        ),
        omitted_n=0, label_ids=[t[0] for t in tokens], thinking=False,
        end_id=end_id, objective="class_digit_then_assistant_end",
        epochs=1, batch_size=1, learning_rate=0.0002, lora_rank=16, lora_alpha=32,
        targets=["q_proj", "v_proj"], attention="sdpa", optimizer="AdamW8bit",
        quantization="double-quantized NF4 BF16", torch=torch.__version__,
        transformers=transformers.__version__, peft=peft.__version__,
        bitsandbytes=bnb.__version__, cuda=torch.version.cuda,
        runner_sha256=digest(Path(__file__)),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "validation.json", metadata)
    report("validated", **metadata)
    return by_fold, metadata, baseline["pooled"]


def answer_loss(model, prompt, targets):
    # The last prompt position predicts the digit, which then predicts the stop.
    context = torch.tensor(prompt, device=targets.device)
    inputs = torch.cat((context, targets[:-1])).unsqueeze(0)
    logits = model(input_ids=inputs, logits_to_keep=targets.numel()).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), targets)


def run_fold(fold, train, test, meta):
    output = OUTPUT / f"fold-{fold}"
    output.mkdir(exist_ok=True)
    report("fold_started", fold=fold, train_n=len(train), test_n=len(test))
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    rng.shuffle(train)
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, **SOURCE, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={"use_reentrant": False})
    token_ids = meta["label_ids"]

    def logits(model, ids):
        inputs = torch.tensor([ids], device="cuda")
        return model(input_ids=inputs, logits_to_keep=1).logits[0, -1].float()

    def evaluate(model):
        model.eval()
        predictions = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _, _, ids, _ in test:
                pair = logits(model, ids)[token_ids]
                predictions.append((*pair.tolist(), pair.softmax(0)[1].item()))
        assert all(math.isfinite(value) for row in predictions for value in row)
        return predictions

    base_scores = evaluate(base)
    report("base_evaluated", fold=fold, n=len(base_scores))
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16,
                        lora_alpha=32, target_modules=["q_proj", "v_proj"])).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(params, lr=0.0002)
    total_loss = 0
    targets = [torch.tensor([token, meta["end_id"]], device="cuda") for token in token_ids]
    for step, (_, label, ids, _) in enumerate(train, 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = answer_loss(model, ids, targets[label])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        value = loss.item()
        assert math.isfinite(value)
        total_loss += value
        if step == 1 or step % 25 == 0 or step == len(train):
            report("train", fold=fold, step=step, mean_loss=total_loss / step)
    assert all(torch.isfinite(p).all().item() for p in params)
    model.peft_config["default"].revision = REV
    model.save_pretrained(output / "adapter", safe_serialization=True)
    adapted_scores = evaluate(model)
    predictions = [
        (key, label, fold, fingerprint, *base_score, *adapted_score)
        for (key, label, _, fingerprint), base_score, adapted_score in
        zip(test, base_scores, adapted_scores, strict=True)
    ]
    write_predictions(output / "predictions.csv", predictions)
    results = dict(
        fold=fold, train_n=len(train), test_n=len(test),
        gpu=torch.cuda.get_device_name(),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        mean_train_loss=total_loss / len(train),
        **score_predictions(predictions),
    )
    write_json(output / "metrics.json", results)
    report("fold_complete", **results)
    return results


PREDICTION_COLUMNS = (
    "ingredient_id", "label", "fold", "fingerprint_p1",
    "base_logit_0", "base_logit_1", "base_p1",
    "adapted_logit_0", "adapted_logit_1", "adapted_p1",
)


def write_predictions(path, predictions):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(PREDICTION_COLUMNS)
        writer.writerows(predictions)


def score_predictions(predictions):
    labels = [row[1] for row in predictions]
    return {
        model: metrics(labels, [row[column] for row in predictions])
        for model, column in (("fingerprint_oof", 3), ("base", 6), ("adapted", 9))
    }


def collect_predictions(by_fold):
    predictions = []
    for fold, expected in by_fold.items():
        path = OUTPUT / f"fold-{fold}" / "predictions.csv"
        saved = rows(path)
        assert saved.keys() == {r[0] for r in expected}
        for key, label, _, fingerprint in expected:
            row = saved[key]
            assert int(row["label"]) == label and int(row["fold"]) == fold
            assert float(row["fingerprint_p1"]) == fingerprint
            scores = [float(row[name]) for name in PREDICTION_COLUMNS[3:]]
            assert all(math.isfinite(score) for score in scores)
            predictions.append((key, label, fold, *scores))
    assert len({row[0] for row in predictions}) == len(predictions) == 888
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Run local Qwen3 cardiotoxicity CV.")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    by_fold, meta, expected_fingerprint = validate()
    if args.validate_only:
        return

    fold_metrics = []
    for fold in (3, 1, 2, 4, 5):
        test = by_fold[fold]
        train = [row for other, records in by_fold.items() if other != fold for row in records]
        fold_metrics.append(run_fold(fold, train, test, meta))
        gc.collect()
        torch.cuda.empty_cache()
    predictions = collect_predictions(by_fold)
    pooled = score_predictions(predictions)
    check_metrics(pooled["fingerprint_oof"], expected_fingerprint)
    write_predictions(OUTPUT / "predictions.csv", predictions)
    results = dict(**meta, folds=fold_metrics, pooled=pooled,
                   predictions_sha256=digest(OUTPUT / "predictions.csv"))
    write_json(OUTPUT / "metrics.json", results)
    report("complete", pooled=pooled)


if __name__ == "__main__":
    main()
