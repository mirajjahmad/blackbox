"""Exploratory name controls on the same frozen folds as the fingerprint model."""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from name_bootstrap import compare, read
from suffix_control import suffixes


def main():
    manifest = read("runs/provisional/manifest.csv")
    smiles = {r["ingredient_id"]: r["canonical_smiles"] for r in read("data/provisional/provisional.csv")}
    names = {r["ingredient_id"]: r["fda"]["raw"]["Generic/Proper Name(s)"]
             for r in map(json.loads, Path("data/provisional/provenance.jsonl").read_text(encoding="utf8").splitlines())
             if r["disposition"] == "included"}
    ids = [r["ingredient_id"] for r in manifest]
    assert set(ids) == names.keys() == smiles.keys() and len(ids) == 888
    labels = np.array([int(r["label"]) for r in manifest])
    folds = np.array([int(r["fold"]) for r in manifest])
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fp = csr_matrix(np.array([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[k])) for k in ids]))
    scores = {k: np.full(len(ids), np.nan) for k in ("fingerprint", "suffix", "prefix", "combined")}
    for fold in np.unique(folds):
        train = folds != fold
        features = {"fingerprint": fp}
        for method in ("suffix", "prefix"):
            parts = [suffixes(names[k] if method == "suffix" else names[k][::-1]) for k in ids]
            encoder = DictVectorizer().fit([parts[i] for i in np.flatnonzero(train)])
            features[method] = encoder.transform(parts)
        features["combined"] = hstack([fp, features["suffix"]], format="csr")
        for method, matrix in features.items():
            model = LogisticRegression(max_iter=2000).fit(matrix[train], labels[train])
            scores[method][~train] = model.predict_proba(matrix[~train])[:, 1]
    result = {"auroc": {k: roc_auc_score(labels, v) for k, v in scores.items()}}
    for first, second in [("suffix", "prefix"), ("combined", "fingerprint")]:
        paired = compare([dict(row, p1=scores[first][i], base_p1=scores[second][i])
                          for i, row in enumerate(manifest)])
        result[f"{first}_minus_{second}"] = {k: paired[k] for k in ("difference", "ci95")}
    print(json.dumps(result, indent=2))
    Path("runs/name-increment.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
