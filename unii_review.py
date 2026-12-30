"""Compare as-recorded FDA active names and model structures against FDA UNII."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def parent_key(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return Chem.MolToInchiKey(rdMolStandardize.ChargeParent(mol))

# Download https://precision.fda.gov/uniisearch/archive/latest/UNII_Data.zip
ARCHIVE = Path("data/unii.zip")
SHA256 = "e768525350d17e0eedfa179e62563226e9da0a3d5bda006d27b7b94600a76ee9"


def normalize(name):
    return " ".join((name or "").casefold().split())


def main():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Review changed UNII snapshot before use")
    names = defaultdict(list)
    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open("UNII_Records_4Aug2026.txt") as stream:
            for entry in csv.DictReader(io.TextIOWrapper(stream, encoding="utf8"), delimiter="\t"):
                names[normalize(entry["DISPLAY_NAME"])].append((entry["UNII"], entry["INCHIKEY"], entry["SMILES"]))

    results = []
    for line in Path("data/provisional/provenance.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if not row["ingredient_id"]:
            continue
        active = row["fda"]["raw"]["Active Ingredient(s)"]
        matches = names.get(normalize(active), []) if active else []
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(row["canonical_smiles"]))
        unii, expected, substance = matches[0] if len(matches) == 1 else ("", "", "")
        if not unii:
            status = "no_unique_active_name"
        elif not key or not expected:
            status = "missing_key"
        elif expected == key:
            status = "exact"
        elif expected[:14] == key[:14]:
            status = "connectivity_only"
        else:
            status = "different_connectivity"
        registry_parent = parent_key(substance)
        model_parent = parent_key(row["canonical_smiles"])
        if not registry_parent or not model_parent:
            parent_status = "unavailable"
        elif registry_parent == model_parent:
            parent_status = "same_parent"
        elif registry_parent[:14] == model_parent[:14]:
            parent_status = "parent_connectivity_only"
        else:
            parent_status = "different_parent_connectivity"
        results.append((row["fda"]["row_id"], active, unii, expected, key, status, parent_status))

    with Path("data/provisional/unii_review.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["row_id", "active", "unii", "registry_key", "model_key", "status", "parent_status"])
        writer.writerows(results)
    print(len(results), Counter(row[-1] for row in results))


if __name__ == "__main__":
    main()
