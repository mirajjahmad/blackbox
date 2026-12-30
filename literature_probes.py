"""Relate PubMed title/abstract visibility to frozen embedding probe rankings."""
import json
from pathlib import Path
from statistics import median_low

from name_literature_analysis import csv_rows, summarize


def main():
    folder = Path("runs/name-literature")
    counts = {r["ingredient_id"]: r for r in csv_rows(folder / "counts.csv")}
    records = []
    for row in csv_rows(Path("runs/provisional/manifest.csv")):
        source = counts[row["ingredient_id"]]
        assert source["status"] in ("ok", "no_hit")
        records.append(dict(row, label=int(row["label"]), fold=int(row["fold"]),
                            count=int(source["count"]), flags=source["quality_flags"]))
    cutoff = median_low(r["count"] for r in records)
    scores = list(csv_rows(Path("runs/name-views/predictions.csv")))
    result = {"cutoff": cutoff}
    for model in ("qwen", "phi", "smol"):
        views = {}
        for row in scores:
            if row["model"] == model and row["view"] in ("generic", "canonical"):
                key = (row["ingredient_id"], int(row["fold"]), int(row["label"]), row["view"])
                assert key not in views
                views[key] = float(row["probability"])
        assert len(views) == 2 * len(records) == 1776
        pairs = {r["ingredient_id"]: tuple(views[r["ingredient_id"], r["fold"], r["label"], view]
                 for view in ("generic", "canonical")) for r in records}
        result[model] = {}
        for name, subset in (("all", records), ("unflagged", [r for r in records if not r["flags"]])):
            stats = summarize(subset, pairs, cutoff)
            result[model][name] = stats
            print(model, name, stats["bands"]["matched_low"]["n"],
                  [round(stats["bands"][b]["delta_auroc"], 3) for b in ("matched_low", "matched_high")],
                  round(stats["signed_score_gain_spearman"]["pooled"], 3))
    print("cutoff", cutoff)
    (folder / "probes.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
