"""Frozen CPU ChemBERTa probe against the provisional DICTrank fingerprint OOF."""
import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import FOLDS, metrics, write_csv

ROOT = Path(__file__).resolve().parent
MODEL = "DeepChem/ChemBERTa-100M-MLM"
REVISION = "f5c45f44d3061f0346888f5c09db17ec1146d29d"
WEIGHTS_SHA256 = "cb04edf30124fbd44817ba7715b174aa80b1981b423f721bc8a6007a0c798a99"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def indexed_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["ingredient_id"]: row for row in rows}
    if "" in indexed or len(indexed) != len(rows):
        raise ValueError(f"Missing or duplicate ingredient ID in {path}")
    return indexed


def load_frozen():
    folder = ROOT / "runs/provisional"
    data_path = ROOT / "data/provisional/provisional.csv"
    manifest_path = folder / "manifest.csv"
    oof_path = folder / "oof.csv"
    baseline = json.loads((folder / "metrics.json").read_text())
    hashes = {
        data_path.name: digest(data_path),
        manifest_path.name: digest(manifest_path),
        oof_path.name: digest(oof_path),
    }
    if hashes != {"provisional.csv": baseline["input_sha256"], **baseline["artifact_sha256"]}:
        raise ValueError("Frozen artifact hashes differ from baseline metadata")
    manifest = indexed_rows(manifest_path)
    data = indexed_rows(data_path)
    oof = indexed_rows(oof_path)
    if len(manifest) != 888 or manifest.keys() != data.keys() or manifest.keys() != oof.keys():
        raise ValueError("Frozen cohort IDs disagree")
    groups = {}
    rows = []
    for key, row in manifest.items():
        fold = int(row["fold"])
        group = row["group_id"]
        label = row["label"]
        smiles = data[key]["canonical_smiles"]
        probability = float(oof[key]["probability"])
        if (
            label not in ("0", "1") or label != data[key]["label"] or label != oof[key]["label"]
            or row["fold"] != oof[key]["fold"] or fold not in range(1, FOLDS + 1)
            or not group or groups.setdefault(group, fold) != fold
            or not smiles or any(char.isspace() for char in smiles) or not 0 <= probability <= 1
        ):
            raise ValueError(f"Invalid frozen row for {key}")
        rows.append((key, int(label), fold, smiles, probability))
    return rows, hashes


def embed(rows, cache, threads):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.set_num_threads(threads)
    snapshot = Path(snapshot_download(
        MODEL, revision=REVISION, cache_dir=cache,
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
    ))
    if digest(snapshot / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Checkpoint weights differ from the published digest")
    options = dict(trust_remote_code=False, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
    checkpoint, loading = AutoModelForMaskedLM.from_pretrained(
        snapshot, **options, use_safetensors=True, output_loading_info=True
    )
    if any(loading.get(name) for name in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {loading}")
    model = checkpoint.base_model.to("cpu").eval().requires_grad_(False)
    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings - model.config.pad_token_id - 1)
    tokenized = tokenizer([row[3] for row in rows], truncation=False, verbose=False)["input_ids"]
    eligible = []
    exclusions = []
    for index, tokens in enumerate(tokenized):
        if len(tokens) > limit:
            exclusions.append(dict(ingredient_id=rows[index][0], reason="overlength", tokens=len(tokens)))
        elif tokenizer.unk_token_id in tokens:
            exclusions.append(dict(ingredient_id=rows[index][0], reason="unknown_token", tokens=len(tokens)))
        else:
            eligible.append(index)
    features = np.full((len(rows), model.config.hidden_size), np.nan, dtype=np.float32)
    ordered = sorted(eligible, key=lambda index: len(tokenized[index]))
    with torch.inference_mode():
        for start in range(0, len(ordered), 16):
            indices = ordered[start:start + 16]
            batch = tokenizer.pad({"input_ids": [tokenized[index] for index in indices]}, return_tensors="pt")
            expected = [len(tokenized[index]) for index in indices]
            if batch["attention_mask"].sum(dim=1).tolist() != expected:
                raise ValueError("Padded batch lengths differ from untruncated inputs")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].bool()
            for token in tokenizer.all_special_ids:
                mask &= batch["input_ids"] != token
            if not mask.any(dim=1).all():
                raise ValueError("Empty molecular token sequence")
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            features[indices] = pooled.numpy()
    features = features[eligible]
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) == 0):
        raise ValueError("Nonfinite or zero embeddings")
    if len(features) < 2 or not np.any(np.ptp(features, axis=0)):
        raise ValueError("Degenerate embedding matrix")
    info = dict(
        token_limit=limit, max_tokens=max(map(len, tokenized)), exclusions=exclusions,
        embedding_shape=list(features.shape), torch=torch.__version__,
        transformers=transformers.__version__, threads=threads, device="cpu",
    )
    return [rows[index] for index in eligible], features, info


def compare(rows, features):
    labels = np.array([row[1] for row in rows])
    folds = np.array([row[2] for row in rows])
    fingerprint = np.array([row[4] for row in rows])
    probabilities = np.full(len(rows), np.nan)
    results = []
    seen = set()
    for fold in range(1, FOLDS + 1):
        test = folds == fold
        train = ~test
        held_out_ids = {rows[index][0] for index in np.flatnonzero(test)}
        if seen & held_out_ids or len(held_out_ids) != test.sum():
            raise ValueError("Duplicate held-out ingredient IDs")
        seen.update(held_out_ids)
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, solver="lbfgs"))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            probe.fit(features[train], labels[train])
        probabilities[test] = probe.predict_proba(features[test])[:, 1]
        results.append(dict(fold=fold, chemberta=metrics(labels[test], probabilities[test]),
                            fingerprint=metrics(labels[test], fingerprint[test])))
    if len(seen) != len(rows) or not np.isfinite(probabilities).all():
        raise ValueError("Incomplete held-out predictions")
    pooled = dict(chemberta=metrics(labels, probabilities), fingerprint=metrics(labels, fingerprint))
    return probabilities, pooled, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    rows, hashes = load_frozen()
    retained, features, info = embed(rows, args.cache_dir, args.threads)
    probabilities, pooled, folds = compare(retained, features)
    output = ROOT / "runs/chemberta-cardiac"
    output.mkdir(parents=True, exist_ok=False)
    write_csv(
        output / "predictions.csv",
        ["ingredient_id", "label", "fold", "chemberta_probability", "fingerprint_probability"],
        [(row[0], row[1], row[2], score, row[4]) for row, score in zip(retained, probabilities, strict=True)],
    )
    report = dict(model=MODEL, revision=REVISION, license="MIT", hashes=hashes,
                  weights_sha256=WEIGHTS_SHA256,
                  cohort_size=len(rows), pooled=pooled, folds=folds, **info)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
