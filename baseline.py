"""Run the grouped organ toxicity fingerprint baseline."""

import argparse
import csv
import hashlib
import io
import json
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rdkit
import sklearn
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
FOLDS = 5
THRESHOLD = 0.70


@dataclass(frozen=True)
class Ingredient:
    ingredient_id: str
    label: int
    molecule: Chem.Mol


def read_ingredients(source):
    reader = csv.DictReader(source)
    required = {"ingredient_id", "canonical_smiles", "label"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("CSV requires ingredient_id, canonical_smiles, and label")
    ingredients = {}
    for row in reader:
        ingredient_id = (row["ingredient_id"] or "").strip()
        label = (row["label"] or "").strip()
        smiles = (row["canonical_smiles"] or "").strip()
        if not ingredient_id or ingredient_id in ingredients:
            raise ValueError(f"CSV line {reader.line_num} has a blank or duplicate ingredient_id")
        if label not in {"0", "1"}:
            raise ValueError(f"Expected label 0 or 1 for {ingredient_id}")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError(f"Invalid or empty canonical_smiles for {ingredient_id}")
        ingredients[ingredient_id] = Ingredient(ingredient_id, int(label), molecule)
    if not ingredients:
        raise ValueError("CSV contains no ingredients")
    return [ingredients[key] for key in sorted(ingredients)]


def fingerprint_generator(chirality):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=chirality
    )


def grouping_inputs(ingredients):
    generator = fingerprint_generator(False)
    parents = [
        rdMolStandardize.StereoParent(rdMolStandardize.ChargeParent(row.molecule))
        for row in ingredients
    ]
    return [Chem.MolToSmiles(parent) for parent in parents], generator.GetFingerprints(parents)


def similar_pairs(fingerprints):
    for right, fingerprint in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints[:right])
        for left, similarity in enumerate(similarities):
            if similarity >= THRESHOLD:
                yield left, right


def similarity_groups(parent_keys, fingerprints):
    roots = list(range(len(parent_keys)))

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    def union(left, right):
        left, right = root(left), root(right)
        roots[max(left, right)] = min(left, right)

    first_by_parent = {}
    for index, key in enumerate(parent_keys):
        union(index, first_by_parent.setdefault(key, index))
    for left, right in similar_pairs(fingerprints):
        union(left, right)
    return [root(index) for index in range(len(roots))]


def split_labels(labels, groups):
    if any(len({group for label, group in zip(labels, groups) if label == value}) < FOLDS
           for value in (0, 1)):
        raise ValueError("Each class must occur in at least five groups")
    folds = np.full(len(labels), -1)
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, held_out) in enumerate(splitter.split(labels, labels, groups), start=1):
        folds[held_out] = fold
    return folds


def audit_split(labels, folds, parent_keys, fingerprints):
    parent_folds = {}
    for key, fold in zip(parent_keys, folds):
        if parent_folds.setdefault(key, fold) != fold:
            raise ValueError("Standardized parent appears in multiple folds")
    for left, right in similar_pairs(fingerprints):
        if folds[left] != folds[right]:
            raise ValueError(f"Cross-fold Tanimoto leakage between rows {left} and {right}")
    if set(folds) != set(range(1, FOLDS + 1)):
        raise ValueError("Expected five folds numbered 1 through 5")
    for fold in range(1, FOLDS + 1):
        if set(labels[folds == fold]) != {0, 1}:
            raise ValueError(f"Fold {fold} must contain both classes")


def metrics(labels, probabilities):
    return {
        "n": len(labels),
        "prevalence": float(labels.mean()),
        "average_precision": average_precision_score(labels, probabilities),
        "auroc": roc_auc_score(labels, probabilities),
        "brier": brier_score_loss(labels, probabilities),
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def fit_oof(ingredients, labels, folds):
    generator = fingerprint_generator(True)
    features = np.stack([generator.GetFingerprintAsNumPy(row.molecule) for row in ingredients])
    probabilities = np.empty(len(labels))
    for fold in range(1, FOLDS + 1):
        held_out = folds == fold
        model = LogisticRegression(C=1, max_iter=2000, solver="lbfgs", random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(features[~held_out], labels[~held_out])
        probabilities[held_out] = model.predict_proba(features[held_out])[:, 1]
    return probabilities



def run(input_path, output_dir):
    raw = input_path.read_bytes()
    ingredients = read_ingredients(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    ids = [row.ingredient_id for row in ingredients]
    labels = np.array([row.label for row in ingredients])
    parent_keys, fingerprints = grouping_inputs(ingredients)
    groups = similarity_groups(parent_keys, fingerprints)
    folds = split_labels(labels, groups)
    audit_split(labels, folds, parent_keys, fingerprints)

    probabilities = fit_oof(ingredients, labels, folds)
    fold_metrics = [
        {"fold": fold, **metrics(labels[folds == fold], probabilities[folds == fold])}
        for fold in range(1, FOLDS + 1)
    ]

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "manifest.csv", ["ingredient_id", "label", "group_id", "fold"],
              zip(ids, labels, (ids[group] for group in groups), folds))
    write_csv(output_dir / "oof.csv", ["ingredient_id", "label", "fold", "probability"],
              zip(ids, labels, folds, probabilities))
    report = {
        "seed": SEED,
        "tanimoto_threshold": THRESHOLD,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "artifact_sha256": {
            name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
            for name in ("manifest.csv", "oof.csv")
        },
        "versions": {
            "python": platform.python_version(),
            "rdkit": rdkit.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "folds": fold_metrics,
        "pooled": metrics(labels, probabilities),
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for run artifacts")
    args = parser.parse_args()
    try:
        run(args.input_csv, args.output_dir)
    except (ValueError, OSError, csv.Error, ConvergenceWarning) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
