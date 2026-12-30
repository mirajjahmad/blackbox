"""Refit the provisional DICTrank baseline after excluding flagged FDA rows."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from baseline import (
    FOLDS, SEED, THRESHOLD, ConvergenceWarning, audit_split, fit_oof,
    grouping_inputs, metrics, read_ingredients, write_csv,
)
from export_dictrank import ACTIVE, GENERIC, key

FLAG = "FDA generic differs from active"


def read_index(source):
    rows = {}
    for row in csv.DictReader(io.StringIO(source.decode("utf-8-sig"), newline="")):
        ingredient_id = row["ingredient_id"]
        if not ingredient_id or ingredient_id in rows:
            raise ValueError("Blank or duplicate ingredient_id")
        rows[ingredient_id] = row
    return rows


def check_provenance(source, cohort):
    included = {}
    excluded = set()
    source_ids = set()
    flagged = 0
    for line in source.splitlines():
        row = json.loads(line)
        fda = row["fda"]
        source_id = fda["row_id"]
        if source_id in source_ids:
            raise ValueError(f"Duplicate provenance row {source_id}")
        source_ids.add(source_id)
        flag = FLAG in row["identity_review_flags"]
        names = fda["raw"]
        expected = row["selected_seal_record"] is not None and key(names[GENERIC]) != key(names[ACTIVE])
        if flag != expected:
            raise ValueError(f"Incorrect {FLAG!r} flag for {source_id}")
        flagged += flag
        ingredient_id = row["ingredient_id"]
        if row["disposition"] != "included":
            if ingredient_id is not None:
                raise ValueError(f"Unexpected ingredient ID for {source_id}")
            continue
        if ingredient_id in included or ingredient_id not in cohort:
            raise ValueError(f"Invalid included ingredient ID for {source_id}")
        record = cohort[ingredient_id]
        if (record["canonical_smiles"], record["label"]) != (
            row["canonical_smiles"], str(fda["binary_label"])
        ):
            raise ValueError(f"Provenance structure or label mismatch for {source_id}")
        included[ingredient_id] = source_id
        if flag:
            excluded.add(ingredient_id)
    if included.keys() != cohort.keys():
        raise ValueError("Provenance does not cover the baseline cohort")
    if (len(source_ids), len(included), flagged, len(excluded)) != (1318, 888, 151, 115):
        raise ValueError("Unexpected provenance counts for the pinned provisional cohort")
    return included, excluded


def scores(labels, probabilities):
    positives = int(labels.sum())
    return {"positive": positives, "negative": len(labels) - positives,
            **metrics(labels, probabilities)}


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return raw


def run(export_dir, baseline_dir, output_dir):
    export_report = json.loads((export_dir / "audit.json").read_bytes())
    original = json.loads((baseline_dir / "metrics.json").read_bytes())
    checksums = {**export_report["artifact_sha256"], **original["artifact_sha256"]}
    if checksums["provisional.csv"] != original["input_sha256"]:
        raise ValueError("Baseline and export refer to different input CSVs")
    if (original["seed"], original["tanimoto_threshold"]) != (SEED, THRESHOLD):
        raise ValueError("Unexpected baseline split settings")
    cohort_raw = checked_bytes(export_dir / "provisional.csv", checksums["provisional.csv"])
    provenance = checked_bytes(export_dir / "provenance.jsonl", checksums["provenance.jsonl"])
    cohort = read_index(cohort_raw)
    source_ids, excluded = check_provenance(provenance, cohort)
    manifest = read_index(checked_bytes(baseline_dir / "manifest.csv", checksums["manifest.csv"]))
    original_oof = read_index(checked_bytes(baseline_dir / "oof.csv", checksums["oof.csv"]))
    if manifest.keys() != cohort.keys() or original_oof.keys() != cohort.keys():
        raise ValueError("Manifest and OOF must cover the exact cohort")
    group_folds = {}
    for ingredient_id, row in manifest.items():
        oof = original_oof[ingredient_id]
        fold = row["fold"]
        group = row["group_id"]
        if (
            row["label"] != cohort[ingredient_id]["label"]
            or (row["label"], fold) != (oof["label"], oof["fold"])
            or fold not in {str(i) for i in range(1, FOLDS + 1)}
            or group not in manifest
            or manifest[group]["group_id"] != group
            or group_folds.setdefault(group, fold) != fold
            or not 0 <= float(oof["probability"]) <= 1
        ):
            raise ValueError(f"Inconsistent frozen baseline records for {ingredient_id}")

    ingredients = [
        row for row in read_ingredients(io.StringIO(cohort_raw.decode("utf-8-sig"), newline=""))
        if row.ingredient_id not in excluded
    ]
    ids = [row.ingredient_id for row in ingredients]
    labels = np.array([row.label for row in ingredients])
    folds = np.array([int(manifest[ingredient_id]["fold"]) for ingredient_id in ids])
    audit_split(labels, folds, *grouping_inputs(ingredients))
    refit = fit_oof(ingredients, labels, folds)
    paired = np.array([float(original_oof[ingredient_id]["probability"]) for ingredient_id in ids])

    fold_scores = []
    for fold in range(1, FOLDS + 1):
        held_out = folds == fold
        fold_scores.append({
            "fold": fold,
            "excluded": sum(int(manifest[i]["fold"]) == fold for i in excluded),
            "refit": scores(labels[held_out], refit[held_out]),
            "full_cohort_oof_on_retained": scores(labels[held_out], paired[held_out]),
        })
    output_dir.mkdir(parents=True, exist_ok=False)
    paired_path = output_dir / "paired_oof.csv"
    excluded_path = output_dir / "excluded.csv"
    write_csv(paired_path,
              ["ingredient_id", "fda_row_id", "label", "group_id", "fold",
               "refit_probability", "full_cohort_probability"],
              zip(ids, (source_ids[i] for i in ids), labels,
                  (manifest[i]["group_id"] for i in ids), folds, refit, paired))
    write_csv(excluded_path, ["ingredient_id", "fda_row_id", "label", "fold"],
              ((i, source_ids[i], manifest[i]["label"], manifest[i]["fold"])
               for i in sorted(excluded)))
    report = {
        "excluded_flag": FLAG,
        "all_provenance_rows_with_flag": 151,
        "flagged_outside_baseline": 36,
        "excluded": len(excluded),
        "retained": len(ids),
        "split_audit": {"cross_fold_shared_parents": 0, "cross_fold_tanimoto_violations": 0,
                        "tanimoto_threshold": THRESHOLD, "all_folds_have_both_classes": True},
        "input_sha256": checksums,
        "artifact_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in (paired_path, excluded_path)},
        "folds": fold_scores,
        "pooled": {
            "refit": scores(labels, refit),
            "full_cohort_oof_on_retained": scores(labels, paired),
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for sensitivity artifacts")
    args = parser.parse_args()
    try:
        run(args.export_dir, args.baseline_dir, args.output_dir)
    except (ValueError, OSError, KeyError, csv.Error, ConvergenceWarning) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
