"""CPU-only class-ending ablation on frozen benchmark chemical folds.

Run with uv run --with pypdf==7.4.2 python name_stems.py after saving the two
pinned source files under runs/name-stems as who.pdf and usan.xlsx.

WHO, 2024, ISBN 978-92-4-009938-8:
https://www.who.int/publications/i/item/9789240099388
https://iris.who.int/server/api/core/bitstreams/a042b526-4e17-4f77-b437-42ce85e66219/content
Part IV (printed pp. 55–210) supplies explicit (a) entries and list numbers.
AMA USAN Council, cumulative workbook, USAN Stem List sheet:
https://www.ama-assn.org/about/united-states-adopted-names-usan/united-states-adopted-names-approved-stems
https://www.ama-assn.org/system/files/stem-list-cumulative.xlsx

Use exact case-insensitive, single-word generic names with an explicitly
terminal stem and exact name evidence. Do not split salts, combinations or
formulations, infer matches from suffix spelling alone, or use WHO (b)/(c)
or unlabeled sections. Prefer the longest directly confirmed nested ending.
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from name_bootstrap import read
from qwen_input_diagnostics import generic_name


OUT = Path("runs/name-stems")
MANIFEST = Path("runs/provisional/manifest.csv")
PROVENANCE = Path("data/provisional/provenance.jsonl")
REVIEW = Path("data/provisional/unii_review.csv")
SOURCE_HASHES = {
    "who.pdf": "4ec30943c4f76278f59da9c43a2c4221800f9d85278b3f964ff400200bd786da",
    "usan.xlsx": "88e70ffa6203357626483cc00f051a1384324f9d04a80e480fdfe7baf049fe71",
}
DASHES = str.maketrans("‐‑–−", "----")
VIEWS = ("full_generic", "stem_removed", "initial_removed", "stem_only")
WORD = re.compile(r"[a-z]+")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def terminal_stems(position):
    return set(re.findall(r"(?<!\S)-([a-z]+)(?=\s*(?:/|,|;|\bor\b|$))",
                          " " + position.translate(DASHES).lower().replace("/", " / ")))


def who_evidence(pages):
    """Yield (name, stem, citation) from explicit (a) name lists."""
    stem = None
    section = None
    substem = None
    continuation = False
    for page, body in pages:
        lines = body.translate(DASHES).splitlines()
        for line in lines[3:]:
            # Unindented headings begin with a stem, possibly prefix or infix.
            heading = re.match(r"^([a-z()-]+(?:/[a-z()-]+)*)(?=\s|$)", line)
            if heading and "-" in heading[1]:
                options = terminal_stems(heading[1])
                stem = next(iter(options)) if len(options) == 1 else None
                section = None
            marker = re.match(r"^\s*\(([a-d])\)\s*(.*)", line)
            if marker:
                section, line = marker.groups()
                substem = None
            if not stem or section != "a":
                continue
            # Recognize complete single-word entries and directly labeled substems.
            entries = line.lower().strip().split(",")
            for index, entry in enumerate(entries):
                label = re.match(r"\s*(-[a-z]+|others)\s*:\s*(.*)", entry)
                if label:
                    suffix, entry = label.groups()
                    substem = suffix[1:] if suffix.startswith("-") else None
                elif not (marker or index or continuation):
                    # A first fragment can be the second word of a wrapped name.
                    continue
                match = re.fullmatch(r"([a-z]+)\s*\(([0-9l]{1,3})\).*", entry.strip())
                if match and match[1].endswith(stem):
                    ending = substem if substem and match[1].endswith(substem) else stem
                    yield match[1], ending, f"WHO 2024 p. {page}, -{stem}, list {match[2]}"
            continuation = line.rstrip().endswith(",")


def usan_evidence(workbook):
    with workbook.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            for row, (_, position, substems, _, examples) in enumerate(
                book["USAN Stem List"].values, start=1
            ):
                options = terminal_stems(f"{position or ''} / {substems or ''}")
                for name in re.split(r"[,;\n]", str(examples or "").lower()):
                    name = name.strip()
                    if WORD.fullmatch(name):
                        for stem in sorted(options):
                            if name.endswith(stem):
                                yield name, stem, f"USAN Stem List row {row}, -{stem}"
        finally:
            book.close()


def mask(name, parent_status, evidence):
    result = dict.fromkeys(VIEWS, "")
    result.update(full_generic=name or "", stem="", source="", status="")
    if parent_status not in {"same_parent", "parent_connectivity_only"}:
        result["status"] = "excluded_parent_mapping"
    elif not name or not WORD.fullmatch(name.lower()):
        result["status"] = "missing_or_non_single_word"
    else:
        candidates = evidence.get(name.lower(), {})
        if not candidates:
            result["status"] = "no_confirmed_ending"
        else:
            stem = max(candidates, key=len)
            if len(stem) >= len(name):
                result["status"] = "empty_mask"
            else:
                length = len(stem)
                result.update(status="eligible", stem=stem,
                              source="; ".join(sorted(candidates[stem])),
                              stem_removed=name[:-length], initial_removed=name[length:],
                              stem_only=name[-length:])
    return result


def collect_rows(evidence):
    manifest = read(MANIFEST)
    if len({r["ingredient_id"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate ingredient IDs in manifest")
    with PROVENANCE.open(encoding="utf8") as stream:
        links = {r["ingredient_id"]: r["fda"] for line in stream
                 if (r := json.loads(line))["disposition"] == "included"}
    review = {r["row_id"]: r["parent_status"] for r in read(REVIEW)}
    if {r["ingredient_id"] for r in manifest} != links.keys():
        raise ValueError("Manifest and provenance cohorts differ")
    groups = {}
    rows = []
    for row in manifest:
        if groups.setdefault(row["group_id"], row["fold"]) != row["fold"]:
            raise ValueError("Chemical group crosses frozen folds")
        fda = links[row["ingredient_id"]]
        if int(row["label"]) != fda["binary_label"]:
            raise ValueError("Manifest and provenance labels differ")
        parent = review[fda["row_id"]]
        name, _ = generic_name(fda)
        rows.append(dict(row, fda_row_id=fda["row_id"], parent_status=parent,
                         **mask(name, parent, evidence)))
    return rows


def predict(rows, view):
    labels = np.array([int(r["label"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    values = np.array([r[view] for r in rows])
    scores = np.full(len(rows), np.nan)
    for fold in np.unique(folds):
        test = folds == fold
        classifier = make_pipeline(
            CountVectorizer(analyzer="char", ngram_range=(1, 5), binary=True),
            LogisticRegression(C=1, max_iter=2000),
        )
        classifier.fit(values[~test], labels[~test])
        scores[test] = classifier.predict_proba(values[test])[:, 1]
    return scores


def summarize(rows, scores, replicates=5000):
    """Paired percentile intervals, conditional on the fitted OOF models."""
    labels = np.array([int(r["label"]) for r in rows])
    groups, indices = np.unique([r["group_id"] for r in rows], return_inverse=True)
    point = np.array([roc_auc_score(labels, values) for values in scores])
    rng = np.random.default_rng(5070)
    boot = []
    for weights in rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                                   size=replicates):
        weights = weights[indices]
        if weights[labels == 1].sum() and weights[labels == 0].sum():
            boot.append([roc_auc_score(labels, values, sample_weight=weights)
                         for values in scores])
    samples = np.array(boot)

    def interval(value, draws):
        return dict(estimate=float(value), ci95=np.quantile(draws, [.025, .975]).tolist())

    contrasts = ((0, 1), (0, 2), (2, 1), (0, 3))
    return dict(
        n=len(rows), positives=int(labels.sum()), groups=len(groups),
        folds=dict(Counter(r["fold"] for r in rows)),
        bootstrap_draws=len(samples),
        auroc={view: interval(point[i], samples[:, i]) for i, view in enumerate(VIEWS)},
        difference={f"{VIEWS[i]} minus {VIEWS[j]}":
                    interval(point[i] - point[j], samples[:, i] - samples[:, j])
                    for i, j in contrasts},
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from pypdf import PdfReader

    for name, expected in SOURCE_HASHES.items():
        if sha256(OUT / name) != expected:
            raise ValueError(f"Reference hash mismatch for {name}")
    pdf = PdfReader(OUT / "who.pdf")
    pages = ((page, pdf.pages[page + 5].extract_text()) for page in range(55, 211))
    evidence = defaultdict(lambda: defaultdict(set))
    for entries in (who_evidence(pages), usan_evidence(OUT / "usan.xlsx")):
        for name, stem, citation in entries:
            evidence[name][stem].add(citation)
    masks = collect_rows(evidence)
    eligible = [r for r in masks if r["status"] == "eligible"]
    exact = np.array([r["parent_status"] == "same_parent" for r in eligible])
    with threadpool_limits(limits=1):
        scores = np.array([predict(eligible, view) for view in VIEWS])
        summary = dict(
            total=len(masks),
            coverage=len(eligible) / len(masks),
            status_counts=dict(Counter(r["status"] for r in masks)),
            parent_counts=dict(Counter(r["parent_status"] for r in masks)),
            eligible_by_parent=dict(Counter(r["parent_status"] for r in eligible)),
            distinct_stems=len({r["stem"] for r in eligible}),
            source_sha256=SOURCE_HASHES,
            input_sha256={str(path): sha256(path) for path in (MANIFEST, PROVENANCE, REVIEW)},
            matched=summarize(eligible, scores),
            same_parent_sensitivity=summarize(
                [r for r, keep in zip(eligible, exact, strict=True) if keep], scores[:, exact]),
        )
    write_csv(OUT / "masks.csv", masks)
    write_csv(OUT / "oof.csv", [
        dict(ingredient_id=row["ingredient_id"], **dict(zip(VIEWS, values, strict=True)))
        for row, values in zip(eligible, scores.T, strict=True)
    ])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
