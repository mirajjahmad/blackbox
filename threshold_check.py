"""Exploratory cutoff comparison using matched out-of-fold predictions."""
import csv
import json
from pathlib import Path

import numpy as np


def main():
    folder = Path("runs/matched-representation")
    with (folder / "predictions.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    y = np.array([int(r["label"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    groups, index = np.unique([r["group_id"] for r in rows], return_inverse=True)
    assert len(rows) == len({r["ingredient_id"] for r in rows}) == 884
    cutoff = np.zeros(len(rows))
    for fold in np.unique(folds):
        cutoff[folds == fold] = y[folds != fold].mean()
    rng = np.random.default_rng(5070)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 5000)[:, index]
    results = {}
    for model in ("morgan", "chemberta"):
        natural = np.array([float(r[model + "_natural"]) for r in rows])
        balanced = np.array([float(r[model + "_balanced"]) for r in rows])
        stats = {}
        draws = {}
        for name, predicted in (("default", natural >= .5), ("prevalence", natural >= cutoff),
                                ("balanced", balanced >= .5)):
            correct = predicted == y
            rates = [correct[y == label].mean() for label in (0, 1)]
            stats[name] = dict(specificity=rates[0], sensitivity=rates[1], ba=np.mean(rates))
            draws[name] = np.mean([weights[:, correct & (y == label)].sum(axis=1)
                                   / weights[:, y == label].sum(axis=1) for label in (0, 1)], axis=0)
        for other in ("default", "balanced"):
            stats["prevalence_minus_" + other] = np.quantile(
                draws["prevalence"] - draws[other], [.025, .975]).tolist()
        results[model] = stats
    print(json.dumps(results, indent=2))
    (folder / "thresholds.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
