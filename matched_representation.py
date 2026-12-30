"""Compare frozen ChemBERTa and Morgan features on a matched CPU-only cohort."""

import argparse
import csv
import json
import os
import warnings
from pathlib import Path

import numpy as np
import sklearn
from rdkit import Chem, rdBase
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline import FOLDS, SEED, fingerprint_generator, metrics, write_csv
from chemberta_probe import MODEL, REVISION, ROOT, WEIGHTS_SHA256, digest, embed, indexed_rows, load_frozen

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
BOOTSTRAP_SEED = 5070
METRICS = ("auroc", "average_precision", "brier", "balanced_accuracy")
MODEL_NAMES = ("morgan_natural", "chemberta_natural", "morgan_balanced", "chemberta_balanced")
CONTRASTS = (
    ("chemberta_natural", "morgan_natural"),
    ("chemberta_balanced", "morgan_balanced"),
    ("morgan_balanced", "morgan_natural"),
    ("chemberta_balanced", "chemberta_natural"),
)


def parent_status(provenance_path, review_path, expected_ids):
    with review_path.open(newline="", encoding="utf-8-sig") as stream:
        review = list(csv.DictReader(stream))
    by_row = {row["row_id"]: row["parent_status"] for row in review}
    if len(by_row) != len(review):
        raise ValueError("Duplicate FDA row IDs in UNII review")
    by_ingredient = {}
    visited_rows = set()
    for line in provenance_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["ingredient_id"]
        if not key:
            continue
        row_id = row["fda"]["row_id"]
        if key in by_ingredient or row_id in visited_rows or row_id not in by_row:
            raise ValueError("FDA provenance does not map one-to-one to the UNII review")
        by_ingredient[key] = by_row[row_id]
        visited_rows.add(row_id)
    if by_ingredient.keys() != expected_ids or visited_rows != by_row.keys():
        raise ValueError("UNII review does not match frozen cohort")
    return by_ingredient


def nested_splits(labels, folds, groups):
    if set(folds) != set(range(1, FOLDS + 1)):
        raise ValueError("Missing or unexpected frozen folds")
    group_fold = {}
    for fold in range(1, FOLDS + 1):
        held = folds == fold
        if set(labels[held]) != {0, 1}:
            raise ValueError(f"Frozen fold {fold} needs both classes")
        for group in groups[held]:
            if group_fold.setdefault(group, fold) != fold:
                raise ValueError("Chemical group crosses frozen folds")
    for outer in range(1, FOLDS + 1):
        test = folds == outer
        inner_splits = [
            (~test & (folds != inner), folds == inner)
            for inner in range(1, FOLDS + 1) if inner != outer
        ]
        yield test, inner_splits


def predict(features, labels, train, test, c_value, weight):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, class_weight=weight, solver="lbfgs",
                           max_iter=2000, random_state=SEED),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features[train], labels[train])
    return model.predict_proba(features[test])[:, 1]


def fit_oof(features, labels, splits, weight):
    probabilities = np.full(len(labels), np.nan)
    tuning = []
    for fold, (test, inner_splits) in enumerate(splits, start=1):
        scores = [
            [roc_auc_score(labels[val], predict(features, labels, train, val, c, weight))
             for train, val in inner_splits]
            for c in C_GRID
        ]
        means = np.mean(scores, axis=1)
        best = C_GRID[int(np.argmax(means))]
        tuning.append(dict(fold=fold, selected_c=best, mean_inner_auroc=means.tolist(),
                           inner_auroc=scores))
        probabilities[test] = predict(features, labels, ~test, test, best, weight)
    if not np.isfinite(probabilities).all():
        raise ValueError("Incomplete OOF predictions")
    return probabilities, tuning


def counts(labels, groups):
    return dict(n=len(labels), positive=int(labels.sum()), negative=int((labels == 0).sum()),
                groups=len(set(groups)))


def evaluate(labels, scores):
    return {**metrics(labels, scores),
            "balanced_accuracy": balanced_accuracy_score(labels, scores >= 0.5)}


def deltas(results):
    return {
        f"{left}_minus_{right}": np.array([results[left][m] - results[right][m] for m in METRICS])
        for left, right in CONTRASTS
    }


def paired_bootstrap(labels, groups, predictions, replicates):
    _, indices = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(indices == index) for index in range(indices.max() + 1)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = []
    for _ in range(replicates):
        rows = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if len(np.unique(labels[rows])) == 2:
            samples.append(deltas({
                name: evaluate(labels[rows], values[rows]) for name, values in predictions.items()
            }))
    if not samples:
        raise ValueError("No bootstrap draw contained both classes")
    intervals = {}
    for contrast in samples[0]:
        bounds = np.percentile([sample[contrast] for sample in samples], [2.5, 97.5], axis=0)
        intervals[contrast] = dict(zip(METRICS, bounds.T.tolist(), strict=True))
    return dict(attempted=replicates, valid=len(samples), seed=BOOTSTRAP_SEED, interval_95=intervals)


def summarize(labels, groups, folds, predictions, replicates):
    def subset(mask):
        scores = {name: evaluate(labels[mask], values[mask]) for name, values in predictions.items()}
        return {**counts(labels[mask], groups[mask]), "models": scores,
                "deltas": {name: dict(zip(METRICS, values.tolist(), strict=True))
                           for name, values in deltas(scores).items()}}

    return dict(
        pooled=subset(np.ones(len(labels), dtype=bool)),
        folds=[dict(fold=fold, **subset(folds == fold)) for fold in range(1, FOLDS + 1)],
        paired_group_bootstrap=paired_bootstrap(labels, groups, predictions, replicates),
    )


def run(output, cache, threads, replicates):
    rows, hashes = load_frozen()
    manifest = indexed_rows(ROOT / "runs/provisional/manifest.csv")
    previous = ROOT / "runs/chemberta-cardiac/predictions.csv"
    eligible = indexed_rows(previous)
    provenance = ROOT / "data/provisional/provenance.jsonl"
    review = ROOT / "data/provisional/unii_review.csv"
    statuses = parent_status(provenance, review, manifest.keys())
    hashes.update({path.name if path != previous else "prior_chemberta_predictions.csv": digest(path)
                   for path in (previous, provenance, review)})

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    retained, embeddings, info = embed(rows, cache, threads)
    ids = [row[0] for row in retained]
    if len(ids) != 884 or set(ids) != eligible.keys():
        raise ValueError("Checkpoint eligibility differs from the prior 884-ID probe")
    labels = np.array([row[1] for row in retained])
    folds = np.array([row[2] for row in retained])
    groups = np.array([manifest[key]["group_id"] for key in ids])
    parent = np.array([statuses[key] for key in ids])
    matched = parent == "same_parent"
    splits = list(nested_splits(labels, folds, groups))
    generator = fingerprint_generator(True)
    morgan = np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(row[3]))
                       for row in retained])

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "features.npz", ingredient_id=np.array(ids),
                        morgan=morgan, chemberta=embeddings)
    predictions, tuning = {}, {}
    with threadpool_limits(limits=threads):
        for name in MODEL_NAMES:
            representation, weighting = name.split("_")
            features = morgan if representation == "morgan" else embeddings
            weight = None if weighting == "natural" else "balanced"
            predictions[name], tuning[name] = fit_oof(features, labels, splits, weight)
    write_csv(output / "predictions.csv",
              ["ingredient_id", "label", "fold", "group_id", "parent_status", *MODEL_NAMES],
              zip(ids, labels, folds, groups, parent, *predictions.values(), strict=True))
    report = dict(
        protocol=dict(
            c_grid=C_GRID, selection="mean inner AUROC, ties favor smallest C",
            inner_folds="rotate the four remaining frozen folds in ascending order",
            scaling="fit StandardScaler on each training split for both representations",
            threshold=0.5,
            parent_sensitivity="evaluate unchanged OOF predictions on exact same_parent rows",
            interval="paired percentile bootstrap over whole chemical groups, conditional on OOF fits",
        ),
        versions=dict(numpy=np.__version__, sklearn=sklearn.__version__, rdkit=rdBase.rdkitVersion),
        checkpoint=dict(model=MODEL, revision=REVISION, weights_sha256=WEIGHTS_SHA256, **info),
        input_sha256=hashes, tuning=tuning,
        parent_status_counts={status: counts(labels[parent == status], groups[parent == status])
                              for status in np.unique(parent)},
        matched_cohort=summarize(labels, groups, folds, predictions, replicates),
        same_unii_parent=summarize(labels[matched], groups[matched], folds[matched],
                                   {key: values[matched] for key, values in predictions.items()},
                                   replicates),
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/matched-representation")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.threads < 1 or args.bootstrap < 1:
        parser.error("--threads and --bootstrap must be positive")
    run(args.output, args.cache_dir, args.threads, args.bootstrap)


if __name__ == "__main__":
    main()
