import numpy as np
import pytest

from matched_representation import MODEL_NAMES, nested_splits, paired_bootstrap


def test_nested_splits_keep_outer_test_and_groups_out_of_inner_training():
    folds = np.repeat(np.arange(1, 6), 4)
    labels = np.tile([0, 0, 1, 1], 5)
    groups = np.repeat(np.arange(10), 2)
    for test, inner in nested_splits(labels, folds, groups):
        seen = np.zeros(len(labels), dtype=int)
        for train, val in inner:
            assert not np.any(test & (train | val))
            assert not set(groups[train]) & set(groups[val])
            np.testing.assert_array_equal(train | val, ~test)
            seen += val
        np.testing.assert_array_equal(seen, ~test)

    groups[-1] = groups[0]
    with pytest.raises(ValueError, match="crosses frozen folds"):
        list(nested_splits(labels, folds, groups))


def test_paired_bootstrap_identical_predictions_have_zero_deltas():
    labels = np.array([0, 0, 1, 1, 0, 1])
    groups = np.array([1, 1, 2, 2, 3, 3])
    scores = np.array([0.12, 0.34, 0.78, 0.60, 0.38, 0.48])
    result = paired_bootstrap(labels, groups, dict.fromkeys(MODEL_NAMES, scores), 20)
    assert 0 < result["valid"] <= result["attempted"] == 20
    for interval in result["interval_95"].values():
        assert all(bounds == [0.0, 0.0] for bounds in interval.values())
