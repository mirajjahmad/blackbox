"""Collect PubMed title/abstract phrase counts via Europe PMC for frozen FDA inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen


FROZEN = Path("runs/multi-model-invariance")
OUTPUT = Path("runs/name-literature")
ENDPOINT = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
WINDOW = "FIRST_PDATE:[1600-01-01 TO 2024-12-31]"
PAGE_SIZE = 5
FIELDS = (
    "ingredient_id", "count", "status", "fda_row_id", "name", "quality_flags",
    "query", "url", "retrieved_utc", "api_version", "sample_pmids", "error",
)


def query_url(name):
    phrase = name.replace("\\", "\\\\").replace('"', '\\"')
    query = f'TITLE_ABS:"{phrase}" AND {WINDOW} AND SRC:MED'
    params = dict(query=query, format="json", resultType="idlist", pageSize=PAGE_SIZE,
                  synonym="false")
    return query, ENDPOINT + "?" + urlencode(params)


def quality_flags(name, duplicates):
    flags = []
    if len(name) <= 4:
        flags.append("short_name")
    if " " in name:
        flags.append("multiword")
    if re.search(r"[^A-Za-z ]", name):
        flags.append("nonalphabetic")
    if "(" in name:
        flags.append("parenthetical")
    if re.search(r"\b(HYDROCHLORIDE|MESYLATE|SODIUM|POTASSIUM|SULFATE|ACETATE|"
                 r"PHOSPHATE|BROMIDE|CHLORIDE|TARTRATE|MALEATE|FUMARATE|CITRATE)\b",
                 name.upper()):
        flags.append("possible_salt")
    if duplicates > 1:
        flags.append("shared_name")
    return "|".join(flags)


def decode_response(payload):
    count = payload["hitCount"]
    results = payload["resultList"]["result"]
    if type(count) is not int or count < 0 or len(results) != min(PAGE_SIZE, count):
        raise ValueError("Inconsistent Europe PMC count or result page")
    if any(row.get("source") != "MED" or not row["id"].isdigit() for row in results):
        raise ValueError("Unexpected result source or identifier")
    return dict(count=count, status="no_hit" if count == 0 else "ok",
                api_version=payload["version"], sample_pmids="|".join(row["id"] for row in results))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Collector:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.next_request = 0.0

    def fetch(self, name):
        query, url = query_url(name)
        cache = self.directory / (sha256(url.encode()).hexdigest() + ".json")
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))["row"]
        row = dict(query=query, url=url)
        for attempt in range(4):
            delay = 2 ** attempt
            try:
                with self.lock:
                    time.sleep(max(0, self.next_request - time.monotonic()))
                    self.next_request = time.monotonic() + 0.4
                with urlopen(url, timeout=20) as response:
                    payload = json.load(response)
                row.update(decode_response(payload), retrieved_utc=datetime.now(timezone.utc).isoformat())
                write_json(cache, dict(row=row, response=payload))
                return row
            except HTTPError as error:
                message = str(error)
                if error.code not in (408, 429) and error.code < 500:
                    break
                retry_after = error.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
                if error.code in (429, 503):
                    with self.lock:
                        self.next_request = max(self.next_request, time.monotonic() + delay)
            except (OSError, ValueError, KeyError, TypeError) as error:
                message = str(error)
            if attempt < 3:
                time.sleep(delay)
        return dict(row, count=None, status="failed", error=message,
                    retrieved_utc=datetime.now(timezone.utc).isoformat())


def load_records(source):
    records = json.loads(source.read_text(encoding="utf-8"))["records"]
    if len(records) != 888 or len({r["ingredient_id"] for r in records}) != len(records):
        raise ValueError("Expected 888 unique frozen ingredients")
    if any(not r["inputs"]["name"].strip() for r in records):
        raise ValueError("Missing frozen ingredient name")
    return records


def collect(source, output):
    records = load_records(source)
    names = Counter(record["inputs"]["name"].strip() for record in records)
    collector = Collector(output / "cache")
    results = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for name, result in zip(names, workers.map(collector.fetch, names)):
            results[name] = result
            if len(results) % 100 == 0:
                print(f"{len(results)}/{len(names)} named queries processed", flush=True)

    rows = []
    for record in records:
        name = record["inputs"]["name"].strip()
        rows.append(dict(ingredient_id=record["ingredient_id"], fda_row_id=record["fda_row_id"],
                         name=name, quality_flags=quality_flags(name, names[name]), **results[name]))
    temporary = output / "counts.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "counts.csv")
    coverage = dict(Counter(row["status"] for row in rows))
    write_json(output / "provenance.json", dict(
        source=str(source), source_sha256=sha256(source.read_bytes()).hexdigest(),
        endpoint=ENDPOINT, window=WINDOW, coverage=coverage, unique_names=len(names),
        literature_source="Europe PMC SRC:MED", sample_pmids_per_query=PAGE_SIZE,
        notes="Quoted frozen input names with synonyms disabled. Search uses the index's "
              "phrase tokenization. Counts include the named forms exactly as queried, "
              "including salts and parentheticals. PMIDs are an audit sample.",
    ))
    print(coverage, flush=True)
    return not coverage.get("failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FROZEN / "inputs.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    raise SystemExit(0 if collect(options.source, options.output) else 1)
