import numpy as np
from sklearn.metrics import roc_auc_score

from name_views import compare, probe, trim_letters


def test_trim_removes_same_number_of_letters_from_both_ends():
    assert trim_letters("Ab-Cdefghi", True) == "-efghi"
    assert trim_letters("Ab-Cdefghi", False) == "Ab-Cde"
    assert trim_letters("AB-12", False) is None


def test_held_out_labels_do_not_affect_that_folds_predictions():
    records = [dict(fold=i // 4, label=i % 2) for i in range(12)]
    vectors = np.random.default_rng(0).normal(size=(12, 3))
    original = probe(records, vectors)
    modified = [dict(row, label=1 - row["label"]) if row["fold"] == 1 else row for row in records]
    np.testing.assert_array_equal(original[4:8], probe(modified, vectors)[4:8])


def test_paired_delta_uses_identical_group_resamples():
    records = [dict(ingredient_id=i, label=i % 2, group_id=i // 2) for i in range(8)]
    scores = [0.2, 0.5, 0.3, 0.7, 0.8, 0.8, 0.6, 0.6]
    predictions = {view: dict(enumerate(scores)) for view in ("a", "b")}
    result = compare(records, predictions, ("a", "b"), "a")
    assert result["groups"] == 4
    assert result["views"]["b"]["auroc"]["estimate"] == roc_auc_score([i % 2 for i in range(8)], scores)
    assert result["views"]["b"]["delta"]["ci95"] == [0, 0]
