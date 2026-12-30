"""Paired generic minus SMILES AUROC with the saved group bootstrap intervals."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

folder = Path("runs/name-views")
metrics = json.loads((folder / "metrics.json").read_text())["models"]
with (folder / "predictions.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
fig, ax = plt.subplots(figsize=(12, 6.75))
fig.subplots_adjust(left=.23, right=.92, top=.72, bottom=.29)
fig.text(.055, .88, "Do drug names beat molecular structures?", weight="bold", fontsize=24)
fig.text(.055, .80, "FDA cardiac concern  ·  888 provisional records  ·  Five grouped folds", fontsize=15)
ax.axvline(0, color="#687888", ls="--")
models = {"qwen": "Qwen3-4B", "phi": "Phi-3.5-mini", "smol": "SmolLM2-1.7B"}
for i, model in enumerate(models):
    scores = {}
    pairs = []
    for view in ("generic", "canonical"):
        subset = [r for r in rows if r["model"] == model and r["view"] == view]
        pairs.append({(r["ingredient_id"], r["label"], r["fold"]) for r in subset})
        assert len(subset) == len(pairs[-1]) == 888
        scores[view] = roc_auc_score([int(r["label"]) for r in subset],
                                     [float(r["probability"]) for r in subset])
    assert pairs[0] == pairs[1]
    diff = scores["generic"] - scores["canonical"]
    saved = metrics[model]["core"]["views"]["canonical"]["delta"]
    assert abs(diff + saved["estimate"]) < 1e-9
    lo, hi = [-value for value in reversed(saved["ci95"])]
    print(model, scores, diff, lo, hi)
    ax.plot([lo, hi], [i, i], color="#057974", lw=4, solid_capstyle="round")
    ax.scatter(diff, i, s=130, color="#10304a", zorder=3)
    ax.text(diff, i-.22, f"{diff:+.3f}", ha="center", weight="bold", fontsize=14)
ax.set(xlim=(-.125, .125), ylim=(2.55, -.65), yticks=range(3), yticklabels=list(models.values()))
ax.tick_params(length=0, labelsize=13, pad=8)
ax.spines[:].set_visible(False)
fig.text(.23, .18, "← SMILES ranks better", fontsize=13)
fig.text(.92, .18, "Generic name ranks better →", ha="right", fontsize=13)
fig.text(.055, .085, "AUROC difference with 95% paired intervals across chemical groups. All three intervals include zero.", fontsize=12)
fig.text(.055, .037, "Frozen model embeddings with a logistic classifier trained separately for each input type.", fontsize=11)
fig.savefig("figures/name_views.png", dpi=180)
