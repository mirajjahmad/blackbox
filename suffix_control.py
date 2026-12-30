"""Measure generic-name suffix signal on the frozen chemical folds."""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from name_bootstrap import read


def suffixes(name):
    letters = re.sub("[^a-z]", "", name.lower())
    return {letters[-length:]: 1 for length in range(2, min(len(letters), 6) + 1)}


def main():
    names = {r["row_id"]: r["raw"]["Generic/Proper Name(s)"]
             for r in map(json.loads, Path("data/intake/dictrank.jsonl").read_text(encoding="utf8").splitlines())}
    folder = Path("runs/qwen-input-diagnostics")
    rows = [r for r in read(folder / "predictions.csv") if r["view"] == "name"]
    assert len(rows) == len({r["ingredient_id"] for r in rows}) == 888
    features = [suffixes(names[r["fda_row_id"]]) for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    scores = np.full(len(rows), np.nan)
    for fold in np.unique(folds):
        train = folds != fold
        vectorizer = DictVectorizer()
        x = vectorizer.fit_transform([features[i] for i in np.flatnonzero(train)])
        test = vectorizer.transform([features[i] for i in np.flatnonzero(~train)])
        model = LogisticRegression(max_iter=2000).fit(x, labels[train])
        scores[~train] = model.predict_proba(test)[:, 1]
    print("Suffix AUROC", roc_auc_score(labels, scores))
    (folder / "suffix_scores.json").write_text(json.dumps(dict(zip(
        [r["ingredient_id"] for r in rows], scores.tolist(), strict=True))))


if __name__ == "__main__":
    main()
