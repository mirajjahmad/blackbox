import numpy as np
import pytest
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from multi_model_invariance import cohort_metrics, traversals, weighted_auc


def test_traversals_preserve_stereo_and_are_reproducible():
    mol = Chem.MolFromSmiles("CC[C@H](O)C(=O)N1CCCCC1")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    result = traversals(canonical, "example")
    assert result == traversals(canonical, "example")
    assert len(set(result)) == 5
    assert canonical not in result
    assert all(Chem.MolToSmiles(Chem.MolFromSmiles(item), isomericSmiles=True) == canonical
               for item in result)
    assert traversals("[Na+]", "salt") == []


def test_weighted_auc_preserves_ties_and_marks_single_class_draws():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.2, 0.5, 0.5, 0.9])
    weights = np.array([[1, 1, 1, 1], [3, 5, 2, 1], [1, 0, 1, 0]])
    observed = weighted_auc(labels, scores, weights)
    for i in range(2):
        assert observed[i] == pytest.approx(roc_auc_score(labels, scores, sample_weight=weights[i]))
    assert np.isnan(observed[2])


def test_flip_metrics_distinguish_ties_from_strict_reversals():
    records = [dict(ingredient_id=str(i), label=i, group_id=str(i)) for i in range(2)]
    scores = {
        ("0", "canonical"): dict(logit_0=0, logit_1=0, p1=0.5, label_mass=0.4),
        ("0", "random_1"): dict(logit_0=0, logit_1=1, p1=0.75, label_mass=0.4),
        ("1", "canonical"): dict(logit_0=0, logit_1=2, p1=0.9, label_mass=0.4),
        ("1", "random_1"): dict(logit_0=1, logit_1=0, p1=0.25, label_mass=0.4),
    }
    result = cohort_metrics(records, scores, ("canonical", "random_1"))
    assert result["molecules_with_any_flip"]["estimate"] == 1
    assert result["molecules_with_any_strict_flip"]["estimate"] == 0.5
    assert result["strict_flip_frequency_among_untied_pairs"]["estimate"] == 1
    assert result["mean_absolute_p1_shift"]["estimate"] == pytest.approx(0.45)
