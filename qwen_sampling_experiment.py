"""Repeat corrected Qwen CV with natural or equal-class sampling."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random

import torch

import qwen_cv as cv


def training_sample(records, sampling, seed, fold):
    if sampling == "natural":
        return list(records)
    rng = random.Random(f"{seed}:{fold}:balanced")
    groups = [[row for row in records if row[1] == label] for label in (0, 1)]
    half, remainder = divmod(len(records), 2)
    extra_label = rng.randrange(2)
    return [row for label, group in enumerate(groups)
            for row in rng.choices(group, k=half + remainder * (label == extra_label))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampling", choices=("natural", "balanced"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.OUTPUT = cv.ROOT / "runs" / f"qwen-cardiac-eos-{args.sampling}-{args.seed}"
    cv.SEED = args.seed
    if (cv.OUTPUT / "metrics.json").exists():
        raise SystemExit(f"Completed output already exists at {cv.OUTPUT}")
    folds, metadata, expected_fingerprint = cv.validate()
    metadata.update(sampling=args.sampling, sampling_runner_sha256=cv.digest(Path(__file__)))
    cv.write_json(cv.OUTPUT / "validation.json", metadata)
    fold_metrics = []
    for fold in (3, 1, 2, 4, 5):
        test = folds[fold]
        pool = [row for other, records in folds.items() if other != fold for row in records]
        train = training_sample(pool, args.sampling, args.seed, fold)
        cv.report("sampling", fold=fold, updates=len(train), labels=Counter(r[1] for r in train),
                  unique=len({r[0] for r in train}))
        output = cv.OUTPUT / f"fold-{fold}"
        metrics_path = output / "metrics.json"
        if metrics_path.exists():
            result = json.loads(metrics_path.read_text(encoding="utf-8"))
            cv.report("fold_reused", fold=fold)
        else:
            result = cv.run_fold(fold, train, test, metadata)
            gc.collect()
            torch.cuda.empty_cache()
        fold_metrics.append(result)
    predictions = cv.collect_predictions(folds)
    pooled = cv.score_predictions(predictions)
    cv.check_metrics(pooled["fingerprint_oof"], expected_fingerprint)
    output = cv.OUTPUT / "predictions.csv"
    cv.write_predictions(output, predictions)
    cv.write_json(cv.OUTPUT / "metrics.json", dict(
        **metadata, folds=fold_metrics, pooled=pooled, predictions_sha256=cv.digest(output),
    ))
    cv.report("complete", pooled=pooled)


if __name__ == "__main__":
    main()
