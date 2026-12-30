import csv
import json

import numpy as np
import pytest
from rdkit import DataStructs

from baseline import audit_split, grouping_inputs, read_ingredients, run, similar_pairs, similarity_groups


def bits(indices):
    fingerprint = DataStructs.ExplicitBitVect(2048)
    fingerprint.SetBitsFromList(list(indices))
    return fingerprint


def test_inclusive_threshold_and_transitive_grouping():
    fingerprints = [bits(range(start, start + 17)) for start in (0, 3, 6)]
    assert list(similar_pairs(fingerprints)) == [(0, 1), (1, 2)]
    assert similarity_groups(["a", "b", "c"], fingerprints) == [0, 0, 0]


def test_stereo_and_salt_variants_share_parent():
    ingredients = read_ingredients([
        "ingredient_id,canonical_smiles,label\n",
        "a,C[C@H](O)C(=O)O,0\n",
        "b,C[C@@H](O)C(=O)[O-].[Na+],1\n",
    ])
    keys, fingerprints = grouping_inputs(ingredients)
    assert keys[0] == keys[1]
    assert similarity_groups(keys, fingerprints) == [0, 0]


def test_leakage_audit_recomputes_similarity():
    labels = np.tile([0, 1], 5)
    folds = np.repeat(range(1, 6), 2)
    keys = list(range(10))
    fingerprints = [bits([index]) for index in range(10)]
    audit_split(labels, folds, keys, fingerprints)
    fingerprints[2] = fingerprints[0]
    with pytest.raises(ValueError, match="Cross-fold Tanimoto leakage"):
        audit_split(labels, folds, keys, fingerprints)


def test_run_is_deterministic_under_input_reordering(tmp_path):
    structures = ["CCO", "c1ccccc1", "CC(=O)O", "C1CCCCC1", "CCN", "CC#N",
                  "CCS", "C1CCOCC1", "CC(C)C", "COC"]
    rows = [(f"{index:02d}-{label}", smiles, label)
            for index, smiles in enumerate(structures) for label in (0, 1)]
    for name, ordering in (("first", rows), ("second", reversed(rows))):
        source = tmp_path / f"{name}.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ingredient_id", "canonical_smiles", "label"])
            writer.writerows(ordering)
        run(source, tmp_path / name)

    for artifact in ("manifest.csv", "oof.csv"):
        assert (tmp_path / "first" / artifact).read_bytes() == (
            tmp_path / "second" / artifact
        ).read_bytes()
    report = json.loads((tmp_path / "first" / "metrics.json").read_text())
    assert len(report["folds"]) == 5
    assert report["pooled"]["n"] == len(rows)
    assert report["pooled"]["prevalence"] == 0.5
