"""Plot all paired, unconstrained answers from the balanced pilot."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(seed):
    path = Path(f"runs/qwen-cardiac-eos-balanced-{seed}/paired-explicit-generation.json")
    data = json.loads(path.read_text())
    assert data["seed"] == seed and data["prompt_cell"] == "explicit_canonical"
    rows = {r["ingredient_id"]: r for r in data["rows"]}
    assert len(rows) == len(data["rows"]) == 50
    return rows


a, b = load(5070), load(5071)
assert a.keys() == b.keys()
colors = {"00": "#c5d2dd", "11": "#354958", "10": "#be4426", "01": "#007774"}
fig, ax = plt.subplots(figsize=(12, 6.75))
fig.subplots_adjust(left=.12, right=.77, top=.73, bottom=.24)
changes = 0
for fold in range(1, 6):
    keys = sorted(k for k in a if a[k]["fold"] == fold)
    assert len(keys) == 10
    for x, key in enumerate(keys):
        assert b[key]["fold"] == fold and a[key]["label"] == b[key]["label"]
        pair = a[key]["balanced"]["status"] + b[key]["balanced"]["status"]
        changes += pair[0] != pair[1]
        ax.scatter(x, fold, color=colors[pair], s=840, marker="o")
ax.set(xlim=(-.6, 9.6), ylim=(5.6, .4), xticks=[], yticks=range(1, 6))
ax.set_yticklabels([f"Fold {i}" for i in range(1, 6)], fontsize=13)
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
fig.text(.055, .885, f"Two training seeds, {changes} different answers out of 50", fontsize=24, weight="bold")
fig.text(.055, .80, "Qwen3-4B  /  Class-balanced QLoRA  /  FDA cardiotoxicity concern", fontsize=16)
fig.text(.78, .68, "5070 → 5071", fontsize=14, weight="bold")
for i, (code, label) in enumerate([("10", "Concern → No"), ("01", "No → Concern"),
                                   ("11", "Both concern"), ("00", "Both no concern")]):
    y = .59 - i * .085
    fig.text(.78, y, "●", color=colors[code], fontsize=18)
    fig.text(.808, y, label, fontsize=12)
fig.text(.055, .14, "Each dot is one held-out drug. Both runs used the same structures, folds and prompt.", fontsize=13)
fig.text(.055, .075, "Exploratory pilot  ·  Seed changes affect resampling and adapter initialization  ·  Provisional FDA mappings", fontsize=11)
fig.savefig("figures/seed_comparison.png", dpi=200)
