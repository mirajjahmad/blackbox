"""Paired chemical-group bootstrap of frozen Qwen name vs canonical AUROC."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def read(path):
    with open(path, encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(rows):
    labels = np.array([int(r["label"]) for r in rows])
    scores = np.array([[float(r[k]) for r in rows] for k in ("p1", "base_p1")])
    groups, indices = np.unique([r["group_id"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(5070)
    # Pairwise AUROC gives half credit for ties. Resample whole similarity groups.
    wins = []
    for score in scores:
        diff = score[labels == 1, None] - score[labels == 0]
        wins.append((diff > 0) + 0.5 * (diff == 0))
    delta = wins[0] - wins[1]
    auc = [roc_auc_score(labels, score) for score in scores]
    assert np.isclose(delta.mean(), auc[0] - auc[1])
    samples = []
    for _ in range(50):
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=100)[:, indices]
        pos, neg = weights[:, labels == 1], weights[:, labels == 0]
        samples.extend(((pos @ delta) * neg).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1)))
    return dict(n=len(rows), groups=len(groups), name=auc[0], canonical=auc[1],
                difference=delta.mean(), ci95=np.quantile(samples, [0.025, 0.975]).tolist())


if __name__ == "__main__":
    manifest = {r["ingredient_id"]: r for r in read("runs/provisional/manifest.csv")}
    matched = {r["row_id"] for r in read("data/provisional/unii_review.csv")
               if r["parent_status"] == "same_parent"}
    folder = Path("runs/qwen-input-diagnostics")
    rows = [r for r in read(folder / "predictions.csv") if r["view"] == "name"]
    assert len(rows) == len(manifest) and {r["ingredient_id"] for r in rows} == manifest.keys()
    for row in rows:
        record = manifest[row["ingredient_id"]]
        assert all(row[k] == record[k] for k in ("fold", "label"))
        row["group_id"] = record["group_id"]
    result = {"all": compare(rows), "matched": compare([r for r in rows if r["fda_row_id"] in matched])}
    print(result)
    (folder / "name_bootstrap.json").write_text(json.dumps(result, indent=2))
