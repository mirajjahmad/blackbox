"""Paired frozen-Qwen cardiotoxicity evaluation using local artifacts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import qwen_cv as cv


def select_ids(ids_by_fold, pilot=False):
    rng = random.Random(cv.SEED)
    samples = {fold: rng.sample(sorted(ids_by_fold[fold]), 10) for fold in cv.FOLDS}
    return {fold: ids[:1] for fold, ids in samples.items()} if pilot else samples


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preflight(pilot):
    baseline = read_json(cv.BASELINE / "metrics.json")
    saved_metrics = read_json(cv.OUTPUT / "metrics.json")
    manifest_path = cv.BASELINE / "manifest.csv"
    data_path = cv.DATA / "provisional.csv"
    saved_path = cv.OUTPUT / "predictions.csv"
    manifest_hash, data_hash, saved_hash = map(cv.digest, (manifest_path, data_path, saved_path))
    if (
        manifest_hash != baseline["artifact_sha256"]["manifest.csv"]
        or manifest_hash != saved_metrics["manifest_sha256"]
        or data_hash != baseline["input_sha256"]
        or data_hash != saved_metrics["data_sha256"]
        or saved_hash != saved_metrics["predictions_sha256"]
        or any(saved_metrics[key] != expected for key, expected in {
            "model": cv.MODEL, "revision": cv.REV, "prompt": cv.PROMPT, "thinking": False,
        }.items())
    ):
        raise ValueError("Frozen artifacts do not match the corrected cardiac run")

    manifest = cv.rows(manifest_path)
    data = cv.rows(data_path)
    saved = cv.rows(saved_path)
    if manifest.keys() != data.keys() or manifest.keys() != saved.keys() or len(manifest) != 888:
        raise ValueError("Frozen artifacts have different ingredient sets")
    ids_by_fold = {fold: [] for fold in cv.FOLDS}
    for key, row in manifest.items():
        ids_by_fold[int(row["fold"])].append(key)
    samples = select_ids(ids_by_fold, pilot)

    tokenizer = cv.AutoTokenizer.from_pretrained(cv.MODEL, **cv.SOURCE)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    opening, = encode("<think>")
    closing, = encode("</think>")
    separator = encode("\n\n")
    label_ids = saved_metrics["label_ids"]
    # The added closing token isolates the separator from preceding generated tokens.
    if "</think>" not in tokenizer.get_added_vocab() or len(set(label_ids)) != 2:
        raise ValueError("Unexpected closing marker or label IDs")
    for label, token in enumerate(label_ids):
        if encode(str(label)) != [token] or encode(f"</think>\n\n{label}") != [
            closing, *separator, token,
        ]:
            raise ValueError("Label does not extend the final-answer prefix by one token")

    records = []
    for fold, keys in samples.items():
        for key in keys:
            label = manifest[key]["label"]
            reference = saved[key]
            if (label not in ("0", "1") or label != data[key]["label"]
                    or label != reference["label"] or int(reference["fold"]) != fold):
                raise ValueError(f"Frozen row mismatch for {key}")
            smiles = data[key]["canonical_smiles"]
            if not smiles or any(char.isspace() for char in smiles):
                raise ValueError(f"Invalid canonical SMILES for {key}")
            messages = cv.prompt_messages(smiles)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            off = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            off_ids = encode(off)
            if (not prompt.endswith("<|im_start|>assistant\n")
                    or off != prompt + "<think>\n\n</think>\n\n"
                    or len(off_ids) + 1 > cv.MAX_TOKENS
                    or any(encode(off + str(y)) != off_ids + [token]
                           for y, token in enumerate(label_ids))):
                raise ValueError(f"Unexpected chat or answer boundary for {key}")
            base = {name: float(reference[f"base_{name}"]) for name in ("logit_0", "logit_1", "p1")}
            if not all(map(math.isfinite, base.values())) or not 0 <= base["p1"] <= 1:
                raise ValueError(f"Invalid saved scores for {key}")
            records.append((dict(ingredient_id=key, fold=fold, label=int(label), base=base),
                            encode(prompt)))

    metadata = dict(
        model=cv.MODEL, revision=cv.REV, seed=cv.SEED, mode="pilot" if pilot else "full",
        manifest_sha256=manifest_hash, data_sha256=data_hash, saved_predictions_sha256=saved_hash,
        runner_sha256=cv.digest(Path(__file__)), prompt=cv.PROMPT, label_ids=label_ids,
        opening=opening, closing=closing, separator=separator, sampled_ids=samples,
        max_prompt_tokens=max(len(ids) for _, ids in records),
    )
    return tokenizer, records, metadata


def completion(tokens, opening, closing, stop_ids, budget):
    if tokens and tokens[-1] == closing:
        if tokens[0] == opening and tokens.count(opening) == 1:
            return "complete"
        return "invalid_thinking_boundary"
    if tokens and tokens[-1] in stop_ids:
        return "stopped_before_closure"
    return "token_budget" if len(tokens) == budget else "stopped_before_closure"


def evaluate(model, records, metadata, tokenizer, budget, output):
    torch = cv.torch
    stop_ids = set(tokenizer.all_special_ids)
    eos_ids = model.generation_config.eos_token_id
    stop_ids.update(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    stop_ids.discard(None)
    stop_ids.discard(metadata["opening"])
    stop_ids.add(metadata["closing"])
    config = cv.transformers.GenerationConfig(
        max_new_tokens=budget, do_sample=False, num_beams=1, use_cache=True,
        eos_token_id=sorted(stop_ids), pad_token_id=tokenizer.pad_token_id,
    )
    if metadata["max_prompt_tokens"] + budget + len(metadata["separator"]) + 1 > (
        model.config.max_position_embeddings
    ):
        raise ValueError("Generation and answer prefix exceed the model context window")

    results = []
    with output.open("x", encoding="utf-8") as stream, torch.inference_mode(), (
        torch.autocast("cuda", dtype=torch.bfloat16)
    ):
        for record, ids in records:
            inputs = torch.tensor([ids], device="cuda")
            generated = model.generate(
                inputs, attention_mask=torch.ones_like(inputs), generation_config=config,
            )
            tokens = generated[0, len(ids):].tolist()
            status = completion(tokens, metadata["opening"], metadata["closing"], stop_ids, budget)
            result = dict(record, status=status, generated_tokens=len(tokens), thinking=None)
            if status == "complete":
                separator = generated.new_tensor([metadata["separator"]])
                prefix = torch.cat((generated, separator), dim=1)
                logits = model(input_ids=prefix, logits_to_keep=1, use_cache=False).logits
                pair = logits[0, -1, metadata["label_ids"]].float()
                if not torch.isfinite(pair).all().item():
                    raise ValueError("Non-finite final-answer logits")
                logit_0, logit_1 = pair.tolist()
                result["thinking"] = dict(logit_0=logit_0, logit_1=logit_1,
                                          p1=pair.softmax(0)[1].item())
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            results.append(result)
    return results


def summarize(records):
    paired = [row for row in records if row["status"] == "complete"]

    def score(group, method):
        if not group:
            return None
        labels = [row["label"] for row in group]
        scores = [row[method]["p1"] for row in group]
        if len(set(labels)) == 2:
            return cv.metrics(labels, scores)
        return dict(n=len(labels), prevalence=sum(labels) / len(labels),
                    average_precision=None, auroc=None,
                    brier=sum((y - p)**2 for y, p in zip(labels, scores)) / len(labels))

    return dict(n=len(records), complete_n=len(paired),
                status_counts=dict(Counter(row["status"] for row in records)),
                base_all=score(records, "base"), base_paired=score(paired, "base"),
                thinking_paired=score(paired, "thinking"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot",
                        help="One or ten sampled ingredients per fold, respectively.")
    parser.add_argument("--preflight", action="store_true", help="Validate on CPU without loading weights.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, help="New directory for evaluation results.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not args.preflight and args.output is None:
        parser.error("--output is required for evaluation")

    tokenizer, records, metadata = preflight(args.mode == "pilot")
    cv.report("tokenizer_validated", n=len(records), **metadata)
    if args.preflight:
        return

    torch = cv.torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("Evaluation requires CUDA with native BF16 support")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata.update(max_new_tokens=args.max_new_tokens, decoding="greedy",
                    quantization="double-quantized NF4 BF16", attention="sdpa",
                    torch=torch.__version__, transformers=cv.transformers.__version__,
                    bitsandbytes=cv.bnb.__version__, gpu=torch.cuda.get_device_name())
    cv.write_json(args.output / "protocol.json", metadata)
    model = cv.AutoModelForCausalLM.from_pretrained(
        cv.MODEL, **cv.SOURCE, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
        quantization_config=cv.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = cv.prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    results = evaluate(model, records, metadata, tokenizer, args.max_new_tokens,
                       args.output / "predictions.jsonl")
    summary = dict(pooled=summarize(results), folds={
        fold: summarize([row for row in results if row["fold"] == fold]) for fold in cv.FOLDS
    })
    cv.write_json(args.output / "metrics.json", summary)
    cv.report("complete", pooled=summary["pooled"])


if __name__ == "__main__":
    main()
