"""Run frozen binary next-token scoring on equivalent SMILES traversals.

Use the repository environment for prepare/summarize and the CUDA environment
for score. Run each model sequentially. Artifacts are written under runs/.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

from qwen_input_diagnostics import DATA, MANIFEST, ROOT, generic_name, index, read_csv, read_json, sha256, write_json

OUTPUT = ROOT / "runs/multi-model-invariance"
CACHE = Path(gettempdir()) / "rtx5070-qlora-smoke/hf-cache"
MODELS = {
    "qwen": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "apache-2.0", 4.0),
    "phi": ("microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77", "mit", 3.8),
    "smol": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674", "apache-2.0", 1.7),
}
PROMPT = (
    "Classify FDA drug-induced cardiotoxicity concern from the {source}. "
    "Reply with 1 for concern or 0 for no concern.\n{value}"
)
MAX_TOKENS = 1024
VIEWS = ("canonical", *(f"random_{i}" for i in range(1, 6)))
SEED = 5070


def traversals(canonical, key):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(canonical)
    if mol is None or Chem.MolToSmiles(mol, isomericSmiles=True) != canonical:
        raise ValueError(f"Invalid canonical input {key}")
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % (2**31 - 1) + 1
    variants = []
    seen = {canonical}
    for candidate in Chem.MolToRandomSmilesVect(mol, 512, randomSeed=seed, isomericSmiles=True):
        if candidate in seen:
            continue
        parsed = Chem.MolFromSmiles(candidate)
        if parsed is None or Chem.MolToSmiles(parsed, isomericSmiles=True) != canonical:
            raise ValueError(f"Isomeric round trip failed for {key}")
        variants.append(candidate)
        seen.add(candidate)
        if len(variants) == 5:
            break
    return variants


def prepare(output):
    from rdkit import rdBase

    data_path = DATA / "provisional.csv"
    provenance_path = DATA / "provenance.jsonl"
    data, manifest = map(read_csv, (data_path, MANIFEST))
    with provenance_path.open(encoding="utf-8") as stream:
        provenance = index(row for line in stream if (row := json.loads(line))["disposition"] == "included")
    if len(data) != 888 or data.keys() != manifest.keys() or data.keys() != provenance.keys():
        raise ValueError("The cohort does not match the 888-drug manifest")
    rows = []
    for key, row in data.items():
        canonical = row["canonical_smiles"]
        source = provenance[key]
        fda = source["fda"]
        if canonical != source["canonical_smiles"] or row["label"] != manifest[key]["label"] or int(row["label"]) != fda["binary_label"]:
            raise ValueError(f"Reference mismatch for {key}")
        variants = [canonical, *traversals(canonical, key)]
        name, reason = generic_name(fda)
        inputs = {view: variants[i] if i < len(variants) else None for i, view in enumerate(VIEWS)}
        inputs["name"] = name
        exclusions = {view: "insufficient_unique_traversals_after_512_draws" for view in VIEWS if inputs[view] is None}
        if reason:
            exclusions["name"] = reason
        rows.append(dict(ingredient_id=key, label=int(row["label"]), group_id=manifest[key]["group_id"],
                         fold=int(manifest[key]["fold"]), fda_row_id=fda["row_id"],
                         inputs=inputs, exclusions=exclusions))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "inputs.json", dict(records=rows, rdkit=rdBase.rdkitVersion,
        input_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (data_path, provenance_path, MANIFEST)}))
    print(Counter(reason for row in rows for reason in row["exclusions"].values()), flush=True)


def encode(tokenizer, content, family):
    kwargs = dict(enable_thinking=False) if family == "qwen" else {}
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True, **kwargs)
    if family == "qwen" and not rendered.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Expected the closed Qwen thinking prefix")
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    # Phi's SentencePiece tokenizer inserts a shared whitespace token before either bare digit.
    # Condition on it so both classes are scored at the final digit position.
    if family == "phi":
        ids = [*ids, 29871]
    label_ids = []
    for label in ("0", "1"):
        completed = tokenizer.encode(rendered + label, add_special_tokens=False)
        if len(completed) != len(ids) + 1 or completed[:-1] != ids:
            raise ValueError(f"{family}: unstable label boundary {label}: {rendered[-100:]!r}")
        label_ids.append(completed[-1])
    if len(set(label_ids)) != 2:
        raise ValueError("Binary labels resolve to the same token")
    return rendered, ids, label_ids


def score(output, family, batch_size, pilot):
    import bitsandbytes
    import torch
    import transformers
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    started = perf_counter()
    runner_sha256 = sha256(Path(__file__))
    model_id, revision, license_id, parameters_b = MODELS[family]
    source = dict(revision=revision, cache_dir=CACHE, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **source)
    records = read_json(output / "inputs.json")["records"]
    jobs, rows = [], []
    label_ids = None
    contexts = VIEWS if family == "qwen" else (*VIEWS, "name")
    for record in records[:8] if pilot else records:
        for view in contexts:
            value = record["inputs"][view]
            row = dict(ingredient_id=record["ingredient_id"], view=view, input=value,
                       exclusion=record["exclusions"].get(view))
            rows.append(row)
            if value is None:
                continue
            source_name = "drug generic name" if view == "name" else "SMILES"
            content = PROMPT.format(source=source_name, value=value)
            rendered, ids, current_labels = encode(tokenizer, content, family)
            if label_ids is None:
                label_ids = current_labels
            if label_ids != current_labels:
                raise ValueError("Label token IDs vary across inputs")
            row.update(prompt=rendered, tokens_including_label=len(ids) + 1)
            if row["tokens_including_label"] > MAX_TOKENS:
                row["exclusion"] = "token_limit"
                continue
            jobs.append((row, ids))
    print(f"{family}: {len(jobs)} jobs, label token IDs {label_ids}", flush=True)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This run requires native CUDA BF16")
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, **source, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    model.config.use_cache = False
    jobs.sort(key=lambda job: len(job[1]))
    suffix = ".pilot" if pilot else ""
    prediction_path = output / f"{family}{suffix}.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        def save(row):
            stream.write(json.dumps(row, allow_nan=False) + "\n")

        for row in rows:
            if row["exclusion"]:
                save(row)
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            width = max(len(ids) for _, ids in batch)
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            inputs = torch.tensor([ids + [pad] * (width - len(ids)) for _, ids in batch], device="cuda")
            lengths = torch.tensor([len(ids) for _, ids in batch], device="cuda")
            # The causal mask also masks right padding for every scored position.
            positions, diagonal = (lengths - 1).unique(return_inverse=True)
            logits = model(input_ids=inputs, logits_to_keep=positions).logits[
                torch.arange(len(batch), device="cuda"), diagonal].float()
            pair = logits[:, label_ids]
            p1 = pair.softmax(dim=-1)[:, 1]
            mass = (pair.logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp()
            greedy = logits.argmax(dim=-1)
            for (row, _), values in zip(batch, torch.column_stack((pair, p1, mass, greedy)).tolist(), strict=True):
                logit_0, logit_1, probability, label_mass, greedy_id = values
                row.update(logit_0=logit_0, logit_1=logit_1, p1=probability,
                           label_mass=label_mass, greedy_token_id=int(greedy_id))
                save(row)
            stream.flush()
            if start // batch_size % 25 == 0:
                print(f"{family}: {min(start + batch_size, len(jobs))}/{len(jobs)}", flush=True)
    write_json(output / f"{family}{suffix}.metadata.json", dict(
        model=model_id, revision=revision, license=license_id, parameters_b=parameters_b,
        model_card=f"https://huggingface.co/{model_id}/blob/{revision}/README.md",
        inputs_sha256=sha256(output / "inputs.json"), predictions_sha256=sha256(prediction_path),
        runner_sha256=runner_sha256, label_ids=label_ids, seed=SEED, max_tokens=MAX_TOKENS,
        assistant_prefill_token_ids=[29871] if family == "phi" else [],
        quantization="double-quantized NF4, BF16 autocast and compute, frozen PEFT preparation",
        attention="sdpa", scoring="first digit token after the assistant prefix", thinking=False,
        gpu=torch.cuda.get_device_name(), max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
        batch_size=batch_size, count=len(rows), scored=len(jobs), duration_seconds=perf_counter() - started))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score", "summarize"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output)
    elif args.stage == "score":
        if args.model is None or args.batch_size < 1:
            parser.error("score requires --model and a positive batch size")
        score(args.output, args.model, args.batch_size, args.pilot)
    else:
        summarize(args.output)


def weighted_auc(labels, scores, weights):
    """Return one tie-aware AUROC for each row of bootstrap weights."""
    import numpy as np

    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    weighted = weights[:, order]
    positives = np.add.reduceat(weighted * labels[order], starts, axis=1)
    negatives = np.add.reduceat(weighted * (1 - labels[order]), starts, axis=1)
    denominator = positives.sum(axis=1) * negatives.sum(axis=1)
    numerator = (positives * (negatives.cumsum(axis=1) - 0.5 * negatives)).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def cohort_metrics(records, indexed_scores, views):
    import numpy as np

    if not records:
        return dict(n=0)
    ids = [row["ingredient_id"] for row in records]
    labels = np.array([row["label"] for row in records])
    groups, inverse = np.unique([row["group_id"] for row in records], return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=5000)
    weights = np.vstack([np.ones(len(records)), draws[:, inverse]])
    metrics = {}
    probabilities = {}
    signs = {}
    for view in views:
        scores = [indexed_scores[key, view] for key in ids]
        probabilities[view] = np.array([score["p1"] for score in scores])
        signs[view] = np.sign([score["logit_1"] - score["logit_0"] for score in scores])

    def interval(values):
        bootstrap = values[1:]
        finite = bootstrap[np.isfinite(bootstrap)]
        return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                    ci95=np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
                    valid_bootstrap_draws=len(finite))

    aucs = {view: weighted_auc(labels, probabilities[view], weights) for view in views}
    for view in views:
        scores = [indexed_scores[key, view] for key in ids]
        metrics[view] = dict(
            auroc=interval(aucs[view]),
            auroc_delta_vs_canonical=interval(aucs[view] - aucs["canonical"]) if "canonical" in aucs else None,
            mean_label_mass=float(np.mean([row["label_mass"] for row in scores])),
            median_label_mass=float(np.median([row["label_mass"] for row in scores])),
            tie_count=int((signs[view] == 0).sum()),
        )

    def weighted_means(values):
        return weights @ values / weights.sum(axis=1)

    randomized = [view for view in views if view.startswith("random_")]
    result = dict(n=len(records), chemical_groups=len(groups), views=metrics)
    if randomized:
        shifts = np.stack([np.abs(probabilities[view] - probabilities["canonical"]) for view in randomized], axis=1)
        random_signs = np.stack([signs[view] for view in randomized], axis=1)
        canonical_signs = signs["canonical"][:, None]
        flips = (random_signs > 0) != (canonical_signs > 0)
        strict_flips = random_signs * canonical_signs < 0
        untied = (random_signs != 0) & (canonical_signs != 0)
        denominator = weights @ untied.sum(axis=1)
        strict_rates = np.divide(weights @ strict_flips.sum(axis=1), denominator,
                                 out=np.full(len(weights), np.nan), where=denominator > 0)
        result.update(
            molecules_with_any_flip=interval(weighted_means(flips.any(axis=1))),
            molecules_with_any_strict_flip=interval(weighted_means(strict_flips.any(axis=1))),
            mean_molecule_flip_frequency=interval(weighted_means(flips.mean(axis=1))),
            strict_flip_frequency_among_untied_pairs=interval(strict_rates),
            untied_pairs=int(untied.sum()), total_pairs=int(untied.size),
            mean_absolute_p1_shift=interval(weighted_means(shifts.mean(axis=1))),
            mean_traversal_auroc=interval(np.mean([aucs[view] for view in randomized], axis=0)),
            mean_traversal_auroc_delta=interval(np.mean([aucs[view] for view in randomized], axis=0) - aucs["canonical"]),
        )
    return result


def summarize(output):
    prepared = output / "inputs.json"
    records = read_json(prepared)["records"]
    expected_ids = {record["ingredient_id"] for record in records}
    all_scores, complete, exclusions, metadata = {}, {}, {}, {}
    for family in MODELS:
        meta = read_json(output / f"{family}.metadata.json")
        path = output / f"{family}.jsonl"
        if meta["inputs_sha256"] != sha256(prepared) or meta["predictions_sha256"] != sha256(path):
            raise ValueError(f"Artifact hash mismatch for {family}")
        metadata[family] = meta
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        contexts = VIEWS if family == "qwen" else (*VIEWS, "name")
        scores = {(row["ingredient_id"], row["view"]): row for row in rows}
        if len(scores) != len(rows) or scores.keys() != {(key, view) for key in expected_ids for view in contexts}:
            raise ValueError(f"Incomplete or duplicate outputs for {family}")
        exclusions[family] = {
            view: dict(Counter(row["exclusion"] for row in rows if row["view"] == view and row["exclusion"]))
            for view in contexts
        }
        all_scores[family] = {key: row for key, row in scores.items() if not row["exclusion"]}
        complete[family] = {key for key in expected_ids if all((key, view) in all_scores[family] for view in VIEWS)}
    common = set.intersection(*complete.values())

    def cohort(ids):
        return [record for record in records if record["ingredient_id"] in ids]

    results = {}
    names_common = expected_ids.copy()
    for family, scores in all_scores.items():
        if family != "qwen":
            names_common &= {key for key in expected_ids if (key, "name") in scores and (key, "canonical") in scores}
    for family, scores in all_scores.items():
        results[family] = dict(
            complete_traversals=cohort_metrics(cohort(complete[family]), scores, VIEWS),
            common_traversals=cohort_metrics(cohort(common), scores, VIEWS),
            canonical_available=cohort_metrics(cohort({key for key in expected_ids if (key, "canonical") in scores}),
                                               scores, ("canonical",)),
        )
        if family != "qwen":
            available_names = {key for key in expected_ids if (key, "name") in scores}
            results[family]["names_only"] = cohort_metrics(cohort(available_names), scores, ("name",))
            names = {key for key in expected_ids if (key, "name") in scores and (key, "canonical") in scores}
            results[family]["names_available"] = cohort_metrics(cohort(names), scores, ("canonical", "name"))
            results[family]["names_common"] = cohort_metrics(cohort(names_common), scores, ("canonical", "name"))
    write_json(output / "metrics.json", dict(
        models=metadata, results=results, exclusions=exclusions, common_traversal_ids=sorted(common),
        common_name_ids=sorted(names_common), attempted_ingredients=len(records),
        bootstrap=dict(draws=5000, seed=SEED, unit="manifest chemical group", method="paired percentile"),
        definitions=dict(
            flip="binary label argmax changed relative to canonical; ties choose 0",
            strict_flip="opposite signs of the binary logit margin, excluding ties",
            mean_traversal_auroc="unweighted mean of the five separate traversal AUROCs",
            mean_absolute_p1_shift="equal-weight mean across molecules of mean absolute shift from canonical",
        ),
        limitations=["Model family, parameter count, pretraining, and native chat template vary together.",
                     "Scores are conditional on the two verified label tokens.",
                     "Provisional benchmark labels and chemical-group assignments are inherited."],
    ))


if __name__ == "__main__":
    main()
