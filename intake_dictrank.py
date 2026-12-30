"""Ingest the pinned FDA DICTrank workbook into JSON Lines and provenance JSON."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook


SOURCE_URL = "https://www.fda.gov/media/178811/download?attachment="
FDA_PAGE = (
    "https://www.fda.gov/science-research/bioinformatics-tools/"
    "drug-induced-cardiotoxicity-rank-dictrank-dataset"
)
EXPECTED_SHA256 = "c50e55f6de01233dca24df749a1bff4fe0745d791b4d97ba05ebd7d9d193eb92"
SHEET = "Table S1"
HEADERS = (
    "Trade Name",
    "Generic/Proper Name(s)",
    "Active Ingredient(s)",
    "Cardiotoxicity",
    "Label Section ",
    "DICT _ Concern",
    "Keywords",
    "DIC Severity Level",
)
EXPECTED_COUNTS = {"most": 341, "less": 527, "ambiguous": 107, "no": 343}
FDA_HTML_COUNTS = {"most": 341, "less": 528, "ambiguous": 106, "no": 343}
BINARY_LABELS = {"most": 1, "less": 1, "ambiguous": None, "no": 0}
EXPECTED_ROWS = 1318
EXPECTED_WITHDRAW = 27


def intake(workbook_bytes):
    """Return source records, binary records, and metadata for the verified workbook."""
    digest = hashlib.sha256(workbook_bytes).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: expected {EXPECTED_SHA256}, got {digest}")

    workbook = load_workbook(BytesIO(workbook_bytes), read_only=True)
    records = []
    counts = Counter()
    withdraw_count = 0
    try:
        rows = workbook[SHEET].iter_rows(values_only=True)
        headers = next(rows, ())
        if headers != HEADERS:
            raise ValueError(f"Unexpected {SHEET} headers: {headers!r}")

        for excel_row, values in enumerate(rows, start=2):
            raw = dict(zip(HEADERS, values))
            concern_value = raw["DICT _ Concern"]
            concern = concern_value.strip().casefold() if isinstance(concern_value, str) else None
            if concern not in BINARY_LABELS:
                raise ValueError(f"Unknown concern at Excel row {excel_row}: {concern_value!r}")
            counts[concern] += 1
            withdraw_count += raw["Label Section "] == "Withdraw"
            records.append({
                "row_id": f"sha256:{digest}:{SHEET}:{excel_row}",
                "excel_row": excel_row,
                "raw": raw,
                "normalized_concern": concern,
                "binary_label": BINARY_LABELS[concern],
            })
    finally:
        workbook.close()

    if len(records) != EXPECTED_ROWS or counts != EXPECTED_COUNTS or withdraw_count != EXPECTED_WITHDRAW:
        raise ValueError(
            f"Unexpected workbook totals: {len(records)} rows, "
            f"concern counts {dict(counts)}, {withdraw_count} Withdraw rows"
        )

    binary_records = [record for record in records if record["binary_label"] is not None]
    metadata = {
        "dataset": "FDA DICTrank",
        "source_url": SOURCE_URL,
        "source_sha256": digest,
        "sheet": SHEET,
        "raw_columns": list(HEADERS),
        "row_count": len(records),
        "withdraw_label_section_count": withdraw_count,
        "normalized_concern_counts": dict(counts),
        "binary_label_mapping": BINARY_LABELS,
        "binary_row_count": len(binary_records),
        "fda_html_url": FDA_PAGE,
        "fda_html_concern_counts": FDA_HTML_COUNTS,
        "workbook_minus_fda_html": {
            concern: counts[concern] - html_count
            for concern, html_count in FDA_HTML_COUNTS.items()
        },
    }
    return records, binary_records, metadata


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Use a local workbook instead of downloading it.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.workbook is None:
            with urlopen(SOURCE_URL, timeout=60) as response:
                workbook_bytes = response.read()
            source_method = "download"
        else:
            workbook_bytes = args.workbook.read_bytes()
            source_method = "local_file"

        records, binary_records, metadata = intake(workbook_bytes)
    except (OSError, ValueError) as error:
        parser.exit(1, f"DICTrank intake failed: {error}\n")

    metadata["source_method"] = source_method
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "dictrank.jsonl", records)
    write_jsonl(args.output_dir / "dictrank_binary.jsonl", binary_records)
    (args.output_dir / "dictrank_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
