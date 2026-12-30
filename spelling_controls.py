"""Compare trade and generic names using only character sequences."""
import json
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from name_bootstrap import compare, read


def normalize(value):
    return re.sub("[^a-z]", "", (value or "").lower())


def predict(strings, y, folds):
    scores = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        test = folds == fold
        classifier = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5)),
                                   LogisticRegression(max_iter=2000))
        classifier.fit(strings[~test], y[~test])
        scores[test] = classifier.predict_proba(strings[test])[:, 1]
    return scores


def main():
    provenance = Path("data/provisional/provenance.jsonl").read_text(encoding="utf8")
    sources = {r["ingredient_id"]: r["fda"]["raw"] for r in map(json.loads, provenance.splitlines())
               if r["disposition"] == "included"}
    rows = []
    for row in read("runs/provisional/manifest.csv"):
        raw = sources[row["ingredient_id"]]
        generic = normalize(raw["Generic/Proper Name(s)"])
        brand = normalize(raw["Trade Name"])
        if min(len(generic), len(brand)) < 3 or generic in brand or brand in generic:
            continue
        rows.append(dict(row, generic=generic, brand=brand))
    y = np.array([int(r["label"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    generic, brand = [predict(np.array([r[k] for r in rows]), y, folds)
                      for k in ("generic", "brand")]
    paired = compare([dict(r, p1=a, base_p1=b) for r, a, b in zip(rows, generic, brand, strict=True)])
    paired["generic"] = paired.pop("name")
    paired["trade"] = paired.pop("canonical")
    anonymous = []
    for seed in range(5070, 5090):
        rng = random.Random(seed)
        ids = np.array([f"{x:08d}" for x in rng.sample(range(100_000_000), len(rows))])
        anonymous.append(roc_auc_score(y, predict(ids, y, folds)))
    paired["anonymous_mean"] = np.mean(anonymous)
    paired["anonymous_range"] = [min(anonymous), max(anonymous)]
    paired["anonymous_by_seed"] = anonymous
    print(json.dumps(paired))
    Path("runs/spelling_controls.json").write_text(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
