"""Render the name-control experiment from its saved metrics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    results = json.loads(Path("runs/name-increment.json").read_text())
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=.29, right=.93, top=.72, bottom=.28)
    fig.text(.06, .88, "How much can a drug’s name tell us?", fontsize=25, weight="bold")
    fig.text(.06, .80, "FDA cardiac concern labels  /  888 provisional records  /  Five grouped folds", fontsize=14)
    methods = ["prefix", "suffix", "fingerprint", "combined"]
    for i, method in enumerate(methods):
        score = results["auroc"][method]
        color = "#166e73" if i > 1 else "#70539d"
        ax.plot([.5, score], [i, i], lw=4, color=color)
        ax.scatter(score, i, s=150, color=color)
        ax.text(score + .008, i, f"{score:.3f}", va="center", fontsize=16, weight="bold")
    ax.set_yticks(range(4), ["First 2–6 letters", "Last 2–6 letters", "Chemical fingerprints", "Fingerprints + endings"])
    ax.set(xlim=(.49, .77), ylim=(3.5, -.5), xlabel="AUROC   ·   0.50 = chance")
    ax.tick_params(length=0, pad=8, labelsize=13)
    ax.xaxis.label.set_size(13)
    ax.axvline(.5, ls="--", color="#667681")
    ax.spines[:].set_visible(False)
    fig.text(.06, .085, "Adding endings to fingerprints changed AUROC by −0.006 (95% interval −0.017 to +0.006).", fontsize=13)
    fig.text(.06, .035, "Logistic regression  /  Paired bootstrap over chemical groups  /  FDA DICTrank", fontsize=11)
    fig.savefig("figures/name_controls.png", dpi=200)


if __name__ == "__main__":
    main()
