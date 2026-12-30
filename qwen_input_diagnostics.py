"""Prepare with the repo Python, then score with the verified Qwen Python.

    .venv/Scripts/python.exe qwen_input_diagnostics.py prepare
    & "$env:TEMP/rtx5070-qlora-smoke/.venv/Scripts/python.exe" -u qwen_input_diagnostics.py score
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/provisional"
REFERENCE = ROOT / "runs/qwen-cardiac"
MANIFEST = ROOT / "runs/provisional/manifest.csv"
OUTPUT = ROOT / "runs/qwen-input-diagnostics"
VIEWS = {
    "name": "drug generic name",
    "random_smiles": "SMILES",
    "descriptors": "molecular descriptors",
    "canonical_control": "SMILES",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def index(records):
    result = {}
    for row in records:
        key = row["ingredient_id"]
        if key in result:
            raise ValueError(f"Duplicate ingredient: {key}")
        result[key] = row
    return result


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return index(csv.DictReader(stream))


def generic_name(fda):
    value = fda["raw"]["Generic/Proper Name(s)"]
    if not isinstance(value, str) or value.strip().casefold() in ("", "na", "n/a"):
        return None, "missing_generic_name"
    if not value.strip().isprintable() or "<|" in value or "|>" in value:
        return None, "invalid_generic_name"
    return value.strip(), None


def randomized_smiles(mol, key, canonical):
    from rdkit import Chem

    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % (2**31 - 1) + 1
    for candidate in Chem.MolToRandomSmilesVect(mol, 16, randomSeed=seed, isomericSmiles=True):
        if candidate == canonical:
            continue
        parsed = Chem.MolFromSmiles(candidate)
        if parsed is None or Chem.MolToSmiles(parsed, isomericSmiles=True) != canonical:
            raise ValueError(f"Randomized SMILES failed isomeric round trip: {key}")
        return candidate, None
    return None, "no_distinct_random_smiles"


def descriptor_block(mol):
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    values = {
        "Molecular weight (Da)": Descriptors.MolWt(mol),
        "Crippen logP": Crippen.MolLogP(mol),
        "Topological polar surface area (angstrom^2)": rdMolDescriptors.CalcTPSA(mol),
        "Hydrogen bond donors": rdMolDescriptors.CalcNumHBD(mol),
        "Hydrogen bond acceptors": rdMolDescriptors.CalcNumHBA(mol),
        "Rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Rings": rdMolDescriptors.CalcNumRings(mol),
        "Heavy atoms": mol.GetNumHeavyAtoms(),
        "Formal charge": sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
    }
    if not all(math.isfinite(value) for value in values.values()):
        return None, "nonfinite_descriptors"
    return "\n".join(f"{name}: {value if isinstance(value, int) else format(value, '.3f')}"
                     for name, value in values.items()), None


def prepare(output):
    from rdkit import Chem, rdBase

    started = perf_counter()
    data_path = DATA / "provisional.csv"
    provenance_path = DATA / "provenance.jsonl"
    predictions_path = REFERENCE / "predictions.csv"
    validation_path = REFERENCE / "validation.json"
    reference = read_json(validation_path)
    audit = read_json(DATA / "audit.json")
    hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in
              (data_path, provenance_path, predictions_path, validation_path, MANIFEST)}
    assert hashes["data/provisional/provisional.csv"] == reference["data_sha256"]
    assert hashes["data/provisional/provenance.jsonl"] == audit["artifact_sha256"]["provenance.jsonl"]
    assert hashes["runs/provisional/manifest.csv"] == reference["manifest_sha256"]
    with provenance_path.open(encoding="utf-8") as stream:
        provenance = index(row for line in stream if (row := json.loads(line))["disposition"] == "included")
    data, saved, manifest = map(read_csv, (data_path, predictions_path, MANIFEST))
    assert data.keys() == saved.keys() == provenance.keys() == manifest.keys()
    assert len(data) == reference["n"] == 888
    records = []
    for key, row in data.items():
        link = provenance[key]
        fda = link["fda"]
        base = saved[key]
        canonical = row["canonical_smiles"]
        assert canonical == link["canonical_smiles"]
        assert row["label"] == base["label"] == manifest[key]["label"] == str(fda["binary_label"])
        assert base["fold"] == manifest[key]["fold"]
        mol = Chem.MolFromSmiles(canonical)
        assert mol is not None and Chem.MolToSmiles(mol, isomericSmiles=True) == canonical
        views = dict(zip(VIEWS, (generic_name(fda), randomized_smiles(mol, key, canonical),
                                 descriptor_block(mol), (canonical, None)), strict=True))
        records.append(dict(ingredient_id=key, label=int(row["label"]), fold=int(base["fold"]),
                            fda_row_id=fda["row_id"], canonical=canonical,
                            base_p1=float(base["base_p1"]),
                            inputs={view: value for view, (value, _) in views.items()},
                            exclusions={view: reason for view, (_, reason) in views.items() if reason}))
    assert len({row["fda_row_id"] for row in records}) == len(records)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "prepared.json", dict(
        records=records, inputs_sha256=hashes, rdkit=rdBase.rdkitVersion,
        runner_sha256=sha256(Path(__file__)), preparation_seconds=perf_counter() - started,
    ))


def paired_metrics(records, metric_fn):
    labels = [row["label"] for row in records]
    observed = metric_fn(labels, [row["p1"] for row in records])
    canonical = metric_fn(labels, [row["base_p1"] for row in records])
    return dict(view=observed, canonical=canonical,
                delta={key: observed[key] - canonical[key]
                       for key in ("average_precision", "auroc", "brier")},
                mean_absolute_p1_shift=sum(abs(row["p1"] - row["base_p1"])
                                           for row in records) / len(records))


def score(output):
    import torch
    import qwen_cv as cv

    started = perf_counter()
    prepared_path = output / "prepared.json"
    prepared = read_json(prepared_path)
    assert prepared["runner_sha256"] == sha256(Path(__file__))
    for path, expected in prepared["inputs_sha256"].items():
        assert sha256(ROOT / path) == expected, path
    reference = read_json(REFERENCE / "validation.json")
    assert (reference["model"], reference["revision"], reference["prompt"], reference["thinking"],
            reference["max_tokens"]) == (cv.MODEL, cv.REV, cv.PROMPT, False, cv.MAX_TOKENS)
    tokenizer = cv.AutoTokenizer.from_pretrained(cv.MODEL, **cv.SOURCE)
    token_ids = reference["label_ids"]
    results = []

    def encode(messages):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        assert prompt.endswith("<think>\n\n</think>\n\n")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        for label, token in enumerate(token_ids):
            assert tokenizer.encode(prompt + str(label), add_special_tokens=False) == ids + [token]
        return ids

    jobs = {view: [] for view in VIEWS}
    for row in prepared["records"]:
        for view, source in VIEWS.items():
            result = {key: row[key] for key in ("ingredient_id", "fda_row_id", "label", "fold", "base_p1")}
            result.update(view=view, exclusion=row["exclusions"].get(view))
            value = row["inputs"][view]
            if value is not None:
                content = cv.PROMPT.replace("canonical SMILES", source).format(smiles=value)
                ids = encode([{"role": "user", "content": content}])
                result["tokens_including_label"] = len(ids) + 1
                if len(ids) + 1 <= cv.MAX_TOKENS:
                    jobs[view].append((result, ids))
                else:
                    result["exclusion"] = "token_limit"
            results.append(result)
    torch.manual_seed(cv.SEED)
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    torch.cuda.reset_peak_memory_stats()
    loading = perf_counter()
    base = cv.AutoModelForCausalLM.from_pretrained(
        cv.MODEL, **cv.SOURCE, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
        quantization_config=cv.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    )
    base.config.use_cache = False
    base = cv.prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    ).eval()
    assert not any(parameter.requires_grad for parameter in base.parameters())
    load_seconds = perf_counter() - loading

    def predict(ids):
        inputs = torch.tensor([ids], device="cuda")
        pair = base(input_ids=inputs, logits_to_keep=1).logits[0, -1].float()[token_ids]
        values = (*pair.tolist(), pair.softmax(0)[1].item())
        assert all(math.isfinite(value) for value in values)
        return values

    comparisons = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        control_started = perf_counter()
        controls = prepared["records"][::80]
        control_max_shift = max(abs(predict(encode(cv.prompt_messages(row["canonical"])))[2] -
                                    row["base_p1"]) for row in controls)
        assert control_max_shift <= 1e-7, control_max_shift
        control_seconds = perf_counter() - control_started
        cv.report("canonical_control", n=len(controls), max_absolute_shift=control_max_shift)
        for view, pending in jobs.items():
            view_started = perf_counter()
            for result, ids in pending:
                result["logit_0"], result["logit_1"], result["p1"] = predict(ids)
            elapsed = perf_counter() - view_started
            scored = [row for row, _ in pending]
            exclusions = Counter(row["exclusion"] for row in results if row["view"] == view
                                 and row["exclusion"])
            comparisons[view] = dict(**paired_metrics(scored, cv.metrics),
                                     exclusions=exclusions, score_seconds=elapsed)
            cv.report("view_complete", input_view=view, **comparisons[view])

    fields = ("ingredient_id", "fda_row_id", "label", "fold", "view", "exclusion",
              "tokens_including_label", "base_p1", "logit_0", "logit_1", "p1")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    excluded = {row["ingredient_id"] for row in results if row["exclusion"]}
    common = {view: paired_metrics([row for row, _ in pending if row["ingredient_id"] not in excluded],
                                   cv.metrics) for view, pending in jobs.items()}
    write_json(output / "metrics.json", dict(
        comparisons=comparisons, common_cohort=common, input_sha256=prepared["inputs_sha256"],
        prepared_sha256=sha256(prepared_path), runner_sha256=prepared["runner_sha256"],
        qwen_cv_sha256=sha256(Path(cv.__file__)), rdkit=prepared["rdkit"], model=cv.MODEL,
        revision=cv.REV, label_ids=token_ids, thinking=False, max_tokens=cv.MAX_TOKENS,
        prompts={view: cv.PROMPT.replace("canonical SMILES", source) for view, source in VIEWS.items()},
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        transformers=cv.transformers.__version__, bitsandbytes=cv.bnb.__version__, peft=cv.peft.__version__,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        preparation_seconds=prepared["preparation_seconds"], load_seconds=load_seconds,
        canonical_control=dict(n=len(controls), max_absolute_p1_shift=control_max_shift,
                               seconds=control_seconds),
        total_score_seconds=perf_counter() - started,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"prepare": prepare, "score": score}[args.stage](args.output)
