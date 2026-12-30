"""Render matched-SMILES invariance from saved runs (requires matplotlib and RDKit)."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, median
from textwrap import wrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent
VIEWS = ("canonical_control", "random_smiles")
THRESHOLD = 0.5
INK = "#172938"
MUTED = "#466071"
FLIP = "#b54b24"
EXAMPLE = "#7930a0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_run(run):
    metrics = json.loads((run / "metrics.json").read_bytes())
    prepared = (run / "prepared.json").read_bytes()
    predictions = (run / "predictions.csv").read_bytes()
    digest = hashlib.sha256(predictions).hexdigest()
    require(hashlib.sha256(prepared).hexdigest() == metrics["prepared_sha256"],
            "Prepared data digest mismatch")
    prompt = metrics["prompts"][VIEWS[0]]
    require(prompt == metrics["prompts"][VIEWS[1]], "Prompt wording differs")
    records = json.loads(prepared)["records"]
    cohort = {record["ingredient_id"]: record for record in records}
    require(len(cohort) == len(records) and cohort, "Invalid prepared cohort")
    summary_path = run / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_bytes())
        require(summary["score_artifact_sha256"] == digest
                and summary["n"] == len(cohort)
                and summary["matched_smiles_prompt"] == prompt,
                "Verified summary disagrees with run")

    scores = {view: {} for view in VIEWS}
    for row in csv.DictReader(io.StringIO(predictions.decode("utf-8"))):
        view, key = row["view"], row["ingredient_id"]
        if view not in scores:
            continue
        record = cohort[key]
        require(key not in scores[view] and not row["exclusion"]
                and row["fda_row_id"] == str(record["fda_row_id"])
                and int(row["label"]) == record["label"]
                and int(row["fold"]) == record["fold"], f"Invalid prediction for {key}")
        p1, logit_0, logit_1 = (float(row[field]) for field in ("p1", "logit_0", "logit_1"))
        require(all(math.isfinite(value) for value in (p1, logit_0, logit_1)),
                f"Nonfinite score or logit for {key}")
        delta = logit_1 - logit_0
        exp = math.exp(-abs(delta))
        expected = 1 / (1 + exp) if delta >= 0 else exp / (1 + exp)
        require(0 <= p1 <= 1 and abs(p1 - expected) < 1e-7, f"Invalid score for {key}")
        scores[view][key] = p1

    require(all(view_scores.keys() == cohort.keys() for view_scores in scores.values()),
            "Incomplete matched cohort")
    pairs = []
    for key, record in sorted(cohort.items()):
        canonical, randomized = (record["inputs"][view] for view in VIEWS)
        molecules = [Chem.MolFromSmiles(smiles) for smiles in (canonical, randomized)]
        require(canonical == record["canonical"] and all(molecules)
                and all(Chem.MolToSmiles(mol, isomericSmiles=True) == canonical
                        for mol in molecules), f"SMILES mismatch for {key}")
        pairs.append((key, scores[VIEWS[0]][key], scores[VIEWS[1]][key]))
    return metrics, prompt, digest, cohort, pairs


def change(pair):
    return abs(pair[2] - pair[1])


def strict_flip(pair):
    return min(pair[1:]) < THRESHOLD < max(pair[1:])


def draw_figure(metrics, cohort, pairs, flips, example, output, quantization):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                         "text.parse_math": False})
    fig = plt.figure(figsize=(12, 6.45), facecolor="white")
    fig.text(.055, .925, "Cardiotoxicity scores across equivalent SMILES",
             fontsize=23, weight="bold")
    thinking = "enabled" if metrics["thinking"] else "disabled"
    fig.text(.056, .878, f'{metrics["model"]}  /  {quantization}  /  thinking {thinking}'
                         f'  /  {len(pairs):,} provisional records', color=MUTED, fontsize=11)

    fig.text(.055, .802, "a   Illustrative threshold crossing", fontsize=13, weight="bold")
    fig.text(.055, .762, "Selected closest to the median absolute change among strict flips.",
             color=MUTED, fontsize=9.5)
    if example is not None:
        key, canonical_score, randomized_score = example
        inputs = cohort[key]["inputs"]
        drawer = rdMolDraw2D.MolDraw2DCairo(1200, 580)
        drawer.drawOptions().padding = .07
        drawer.DrawMolecule(Chem.MolFromSmiles(inputs[VIEWS[0]]))
        drawer.FinishDrawing()
        structure = fig.add_axes([.074, .407, .407, .33])
        structure.imshow(Image.open(io.BytesIO(drawer.GetDrawingText())))
        structure.axis("off")

        y = .355
        for label, view, score in zip(("Canonical SMILES", "Randomized SMILES"), VIEWS,
                                      (canonical_score, randomized_score)):
            fig.text(.055, y, label, weight="bold")
            fig.text(.50, y, f"{score:.4f}", ha="right", weight="bold", color=EXAMPLE)
            lines = wrap(inputs[view], width=83, break_on_hyphens=False)
            fig.text(.055, y - .025, "\n".join(lines), va="top", family="monospace",
                     fontsize=min(7.3, 26 / len(lines)))
            y -= .105
        fig.text(.055, .118, "Values are normalized class scores for FDA concern.", color=MUTED)
    else:
        fig.text(.055, .56, "No strict threshold crossings in this run.", color=MUTED)

    fig.text(.57, .802, "b   Full cohort", fontsize=13, weight="bold")
    fig.text(.57, .762, f"{len(flips):,} strict flips ({len(flips) / len(pairs):.1%})"
                      f"   /   Mean absolute change {fmean(map(change, pairs)):.3f}",
             color=MUTED, fontsize=9.5)
    ax = fig.add_axes([.62, .202, .34, .53])
    ax.set_aspect("equal")
    ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025),
           xlabel="Canonical SMILES score", ylabel="Randomized SMILES score")
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    ax.yaxis.set_major_locator(MultipleLocator(.25))
    for spine in ax.spines.values():
        spine.set_color("#a1b3bf")
    ax.tick_params(colors=MUTED, length=3)
    ax.plot([0, 1], [0, 1], color="#91a4af", lw=1, zorder=1)
    ax.axvline(THRESHOLD, color="#91a4af", lw=1, linestyle="--", zorder=1)
    ax.axhline(THRESHOLD, color="#91a4af", lw=1, linestyle="--", zorder=1)
    for group, color, label in (([pair for pair in pairs if not strict_flip(pair)],
                                  "#26718a", "Other pairs"),
                                 (flips, FLIP, "Strict flips")):
        ax.scatter([pair[1] for pair in group], [pair[2] for pair in group],
                   s=13, color=color, alpha=.48, linewidths=0, label=label)
    if example is not None:
        ax.scatter(example[1], example[2], marker="D", s=57, facecolor=EXAMPLE,
                   edgecolor="white", linewidth=1, zorder=5, label="Illustrative pair")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.145), ncol=3,
              frameon=False, fontsize=8, handletextpad=.25, columnspacing=.65)
    fig.text(.055, .055, "Identical prompt wording in both conditions. Dashed lines mark the 0.5 threshold.",
             fontsize=9, color=MUTED)
    for extension in (".png", ".pdf"):
        fig.savefig(output.with_suffix(extension), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/qwen-wording")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/qwen_invariance",
                        help="Output stem, without extension")
    parser.add_argument("--quantization", default="NF4", help="Run quantization label")
    args = parser.parse_args()
    metrics, prompt, digest, cohort, pairs = load_run(args.run)
    flips = [pair for pair in pairs if strict_flip(pair)]
    example = None
    if flips:
        median_change = median(map(change, flips))
        example = min(flips, key=lambda pair: (abs(change(pair) - median_change), pair[0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw_figure(metrics, cohort, pairs, flips, example, args.output, args.quantization)

    thinking = "enabled" if metrics["thinking"] else "disabled"
    notes = (
        "# Matched SMILES invariance\n\n"
        f'{metrics["model"]} at revision `{metrics["revision"]}` scored {len(pairs):,} '
        f"provisional records with thinking {thinking} and {args.quantization} quantization. "
        "Each point pairs the canonical and randomized SMILES scores for the same record "
        "under identical prompt wording. RDKit canonical isomeric SMILES agreed for every pair. "
        "The normalized class score for FDA drug-induced cardiotoxicity concern is the softmax "
        "of the class 1 logit over the class 0 and class 1 logits. The diagonal marks equal scores. "
        "Dashed lines mark the 0.5 threshold. Strict flips have one score below 0.5 and the other "
        "above 0.5. Scores equal to 0.5 do not count as strict flips.\n\n"
    )
    if example is not None:
        notes += (
            "The illustrative molecule is the strict flip with absolute change closest to "
            "the median among strict flips, breaking ties by lexicographic ingredient ID. "
            f"The median absolute change among strict flips is {median_change:.6f}. "
            f"Selected ingredient ID is `{example[0]}`.\n\n"
        )
    notes += (f"Prediction CSV SHA-256 is `{digest}`.\n\n"
              f"Exact prompt template used for both inputs\n\n```text\n{prompt}\n```\n")
    args.output.with_name(args.output.name + "_notes.md").write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    main()
