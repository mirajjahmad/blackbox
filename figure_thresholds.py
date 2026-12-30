"""Run after threshold_check.py with matplotlib installed."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

data = json.loads(Path("runs/matched-representation/thresholds.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
fig.subplots_adjust(left=.06, right=.97, top=.72, bottom=.27, wspace=.24)
fig.text(.055, .89, "Same scores, different decisions", fontsize=26, weight="bold")
fig.text(.055, .81, "Balanced accuracy on 884 FDA DICTrank records  ·  Five grouped folds", fontsize=15)
for ax, (key, title) in zip(axes, [("morgan", "Morgan fingerprints"), ("chemberta", "Frozen ChemBERTa")]):
    positions = [0, 1, 2]
    values = [data[key][k]["ba"] * 100 for k in ("default", "prevalence", "balanced")]
    ax.set_title(title, loc="left", fontsize=16, weight="bold")
    ax.axhline(50, color="#8995a0", linestyle="--")
    ax.scatter(positions, values, s=180, color=["#536579", "#007e78", "#91559c"])
    for x, y in enumerate(values):
        ax.text(x, y + 1.7, f"{y:.1f}%", ha="center", fontsize=15, weight="bold")
    ax.set_xticks(positions, ["Default\ncutoff", "Adjusted\ncutoff", "Reweighted\ntraining"])
    ax.set(ylim=(47, 73), xlim=(-.45, 2.45), yticks=[50, 60, 70])
    ax.tick_params(length=0, labelsize=12)
    ax.spines[:].set_visible(False)
fig.text(.055, .12, "Adjusted cutoff = share of concern labels in each training fold (~72%). Other cutoffs = 50%.", fontsize=13)
fig.text(.055, .058, "Exploratory analysis  ·  Logistic regression  ·  Provisional structure mappings", fontsize=11)
fig.savefig("figures/thresholds.png", dpi=200)
