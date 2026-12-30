"""Relate dated literature counts to exploratory frozen forced-token scores."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from name_literature import FROZEN, OUTPUT, load_records, write_json


QWEN = Path("runs/qwen-input-diagnostics/predictions.csv")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def frozen_pairs(records, qwen_path, model_paths):
    cohort = {row["ingredient_id"]: row for row in records}
    qwen = {}
    for row in csv_rows(qwen_path):
        if row["view"] != "name" or row["exclusion"]:
            continue
        key = row["ingredient_id"]
        original = cohort[key]
        if (key in qwen or row["fda_row_id"] != original["fda_row_id"]
                or int(row["label"]) != original["label"] or int(row["fold"]) != original["fold"]):
            raise ValueError(f"Qwen input mismatch for {key}")
        qwen[key] = (float(row["p1"]), float(row["base_p1"]))
    models = {"qwen": qwen}
    for path in model_paths:
        scores = defaultdict(dict)
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            view = row["view"]
            if view not in ("name", "canonical") or row.get("exclusion"):
                continue
            key = row["ingredient_id"]
            if view in scores[key] or row["input"] != cohort[key]["inputs"][view]:
                raise ValueError(f"{path.stem} input mismatch for {key}/{view}")
            scores[key][view] = float(row["p1"])
        models[path.stem] = {key: (pair["name"], pair["canonical"])
                             for key, pair in scores.items() if len(pair) == 2}
    return models


def prevalence(rows):
    labels = Counter(row["label"] for row in rows)
    return dict(n=len(rows), negative=labels[0], positive=labels[1],
                positive_fraction=labels[1] / len(rows) if rows else None)


def match_strata(low, high):
    """Sample equally within each label × fold, without using model scores."""
    groups = defaultdict(lambda: ([], []))
    for side, rows in enumerate((low, high)):
        for row in rows:
            groups[row["label"], row["fold"]][side].append(row)
    rng = random.Random(2024)
    samples = ([], [])
    for key in sorted(groups):
        strata = groups[key]
        size = min(map(len, strata))
        for sample, rows in zip(samples, strata, strict=True):
            sample.extend(rng.sample(sorted(rows, key=lambda row: row["ingredient_id"]), size))
    return samples


def band_metrics(rows, pairs):
    summary = prevalence(rows)
    if not summary["positive"] or not summary["negative"]:
        return summary
    labels = [row["label"] for row in rows]
    generic, smiles = zip(*(pairs[row["ingredient_id"]] for row in rows))
    generic_auc = roc_auc_score(labels, generic)
    smiles_auc = roc_auc_score(labels, smiles)
    return dict(summary, generic_auroc=generic_auc, canonical_auroc=smiles_auc,
                delta_auroc=generic_auc - smiles_auc,
                min_count=min(row["count"] for row in rows),
                max_count=max(row["count"] for row in rows))


def paired_association(rows, pairs):
    data = []
    for row in rows:
        generic, smiles = pairs[row["ingredient_id"]]
        correct_direction = 2 * row["label"] - 1
        data.append((row["count"], correct_direction * (generic - smiles)))
    if len(data) < 2:
        return None
    counts, gains = zip(*data)
    if len(set(counts)) < 2 or len(set(gains)) < 2:
        return None
    return float(spearmanr(counts, gains).statistic)


def summarize(records, pairs, cutoff):
    low = [row for row in records if row["count"] <= cutoff]
    high = [row for row in records if row["count"] > cutoff]
    matched_low, matched_high = match_strata(low, high)
    return dict(
        coverage=prevalence(records),
        bands={name: band_metrics(rows, pairs) for name, rows in (
            ("low", low), ("high", high), ("matched_low", matched_low),
            ("matched_high", matched_high),
        )},
        signed_score_gain_spearman={
            "pooled": paired_association(records, pairs),
            **{f"label_{label}": paired_association(
                [row for row in records if row["label"] == label], pairs
            ) for label in (0, 1)},
        },
    )


def analyze(output, source, qwen_path, model_paths):
    records = load_records(source)
    count_path = output / "counts.csv"
    counts = {row["ingredient_id"]: row for row in csv_rows(count_path)}
    if set(counts) != {row["ingredient_id"] for row in records}:
        raise ValueError("Count and frozen cohort IDs differ")

    counted = []
    for record in records:
        count = counts[record["ingredient_id"]]
        if (count["fda_row_id"] != record["fda_row_id"]
                or count["name"] != record["inputs"]["name"].strip()):
            raise ValueError("Count name or FDA row does not match frozen input")
        if count["status"] in ("ok", "no_hit"):
            counted.append(dict(record, count=int(count["count"]), flags=count["quality_flags"]))
    values = sorted(row["count"] for row in counted)
    if not values:
        raise ValueError("No successful literature queries")
    cutoff = values[(len(values) - 1) // 2]
    pairs = frozen_pairs(records, qwen_path, model_paths)
    common = [row for row in counted if all(row["ingredient_id"] in model for model in pairs.values())]
    # Remove forms most likely to be sensitive to index tokenization or ambiguous naming.
    flagged = {"short_name", "nonalphabetic", "possible_salt", "shared_name"}
    simple = [row for row in common if not flagged.intersection(row["flags"].split("|"))]
    write_json(output / "exploratory.json", dict(
        inputs_sha256={str(path): sha256(path.read_bytes()).hexdigest()
                       for path in (source, count_path, qwen_path, *model_paths)},
        coverage={status: prevalence([row for row in records
                                       if counts[row["ingredient_id"]]["status"] == status])
                  for status in ("ok", "no_hit", "failed")},
        common_pair_coverage=prevalence(common),
        available_pair_coverage={name: prevalence([row for row in counted
                                                   if row["ingredient_id"] in scores])
                                 for name, scores in pairs.items()},
        cutoff_inclusive_low=cutoff,
        models={name: summarize(common, scores, cutoff) for name, scores in pairs.items()},
        sensitivity_excluded_flags=sorted(flagged),
        sensitivity={name: summarize(simple, scores, cutoff) for name, scores in pairs.items()},
        method="Shared drug coverage across all representations and models. Low is at or below "
               "the lower median count among successful queries. Matching samples equal numbers "
               "per FDA binary label and fold from both bands with seed 2024. Signed score gain "
               "is (generic score - canonical score) × (2 × label - 1).",
        qwen_reference="Frozen name p1 versus paired base_p1 from the same diagnostic table.",
        caveats=[
            "Exploratory forced-token scores compare relative preference for two label tokens. "
            "They may carry little total next-token probability and cannot be read as generated "
            "answers or calibrated toxicity probabilities.",
            "Literal indexed phrase prevalence is a proxy for publication visibility. "
            "Synonyms, formulations, ambiguous terms, and missing dates can bias counts. "
            "The date cutoff cannot establish model training exposure or causal recognition.",
            "Matching controls the FDA concern label mix and folds. Therapeutic-class mix "
            "is unadjusted because these frozen inputs lack a verified class annotation.",
        ],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=FROZEN / "inputs.json")
    parser.add_argument("--qwen", type=Path, default=QWEN)
    parser.add_argument("--models", type=Path, nargs="+",
                        default=[FROZEN / f"{model}.jsonl" for model in ("phi", "smol")])
    options = parser.parse_args()
    analyze(options.output, options.source, options.qwen, options.models)
