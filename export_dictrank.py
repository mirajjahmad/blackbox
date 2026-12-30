"""Export provisional single-ingredient DICTrank rows using pinned Seal structures."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from unicodedata import normalize

from rdkit import Chem

from baseline import write_csv
from intake_dictrank import EXPECTED_SHA256, SOURCE_URL, intake, write_jsonl

FIELDS = ("Trade Name", "Generic/Proper Name(s)", "Active Ingredient(s)")
TRADE, GENERIC, ACTIVE = FIELDS
CONCERN = "DICT _ Concern"
SMILES = "Standardized_SMILES"
INCHI = "Standardized_InChI"
DOI = "10.6084/m9.figshare.24312274.v1"
FILES = {
    "42691171": ("85a3b1e453677b988d7aa034c955c8f36693b3a233052c0cea097836d7f676c1", True),
    "42691174": ("5f77beef10b8f1f3a243cb76546a5cb8bf81a9240cf1ad6dc1270010dab4a6f5", False),
}
LIST_MARKER = re.compile(r"[/;+&\n\r]|,\s|\b(?:and|with)\b")
IDENTITY_EXCLUSIONS = {
    31: "Polymyxin B sulfate is represented by one peptide without sulfate.",
    197: "The gallium-68 preparation kit is represented by a metal-free ligand.",
    235: "The technetium-99m preparation kit is represented by a metal-free ligand.",
    447: "Ferric ferrocyanide is represented by C#N, with no iron.",
    595: "Pentosan polysulfate sodium is represented by a finite fragment without sodium.",
}


def key(value):
    return " ".join(normalize("NFKC", value or "").casefold().split())


def read_structures(directory):
    records = {}
    for file_id, (digest, compressed) in FILES.items():
        raw = (directory / file_id).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for Seal file {file_id}")
        content = gzip.decompress(raw) if compressed else raw
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
        for number, row in enumerate(reader, start=2):
            records[file_id, number] = row
    return records


def exact_join(fda, structures, same_field):
    def terms(row):
        return {(field if same_field else "", key(row[field]))
                for field in FIELDS if key(row[field])}

    index = defaultdict(set)
    for record_id, row in structures.items():
        for term in terms(row):
            index[term].add(record_id)
    edges = {
        row["row_id"]: sorted(set().union(*(index[term] for term in terms(row["raw"]))))
        for row in fda
    }
    reverse = Counter(record for hits in edges.values() for record in hits)
    details = {}
    for row in fda:
        hits = edges[row["row_id"]]
        if not hits:
            status = "unmatched"
        elif len(hits) > 1:
            status = "multiple_seal"
        elif reverse[hits[0]] > 1:
            status = "shared_seal"
        else:
            status = "candidate"
        details[row["row_id"]] = {
            "status": status,
            "seal_records": hits,
            "label_disagreements": [
                record for record in hits
                if key(structures[record][CONCERN]) != row["normalized_concern"]
            ],
        }
    return details


def candidate(fda, seal):
    for names in (fda, seal):
        active = key(names[ACTIVE])
        if (active in {"", "-", "na", "n/a", "none", "unknown", "not applicable"}
                or not any(char.isalpha() for char in active)
                or active.count("(") != active.count(")")):
            return "unresolved_active_name", None
        if any(LIST_MARKER.search(normalize("NFKC", names[field] or "").casefold())
               for field in FIELDS):
            return "possible_combination_or_name_list", None
    if key(fda[ACTIVE]) != key(seal[ACTIVE]):
        return "active_name_mismatch", None

    smiles = (seal[SMILES] or "").strip()
    if not smiles or any(char.isspace() for char in smiles):
        return "invalid_structure", None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms() or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return "invalid_structure", None
    if len(Chem.GetMolFrags(mol)) != 1:
        return "disconnected_structure", None
    if not seal[INCHI] or Chem.MolToInchi(mol) != seal[INCHI]:
        return "structure_identifier_mismatch", None
    return "included", Chem.MolToSmiles(mol)


def export(fda, structures, output_dir):
    same = exact_join(fda, structures, same_field=True)
    any_field = exact_join(fda, structures, same_field=False)
    provenance = []
    for row in fda:
        row_id = row["row_id"]
        narrow, broad = same[row_id], any_field[row_id]
        record_id = None
        smiles = None
        if row["binary_label"] is None:
            reason = "ambiguous_fda_label"
        elif narrow["status"] != "candidate":
            reason = "same_field_" + narrow["status"]
        elif broad["status"] != "candidate" or narrow["seal_records"] != broad["seal_records"]:
            reason = "cross_field_conflict"
        else:
            record_id = narrow["seal_records"][0]
            reason, smiles = candidate(row["raw"], structures[record_id])
            if reason == "included" and row.get("excel_row") in IDENTITY_EXCLUSIONS:
                reason, smiles = "reviewed_identity_exclusion", None

        seal = structures[record_id] if record_id else None
        flags = []
        if seal is not None:
            flags = [
                field for field in (TRADE, GENERIC)
                if key(row["raw"][field]) != key(seal[field])
            ]
            if key(row["raw"][GENERIC]) != key(row["raw"][ACTIVE]):
                flags.append("FDA generic differs from active")
        provenance.append({
            "fda": row,
            "same_field": narrow,
            "any_field": broad,
            "seal_candidates": [
                {"record": hit, **{field: structures[hit][field]
                                   for field in (*FIELDS, CONCERN, SMILES, INCHI)}}
                for hit in broad["seal_records"]
            ],
            "selected_seal_record": record_id,
            "disposition": reason,
            "identity_exclusion_note": (
                IDENTITY_EXCLUSIONS[row["excel_row"]]
                if reason == "reviewed_identity_exclusion" else None
            ),
            "identity_review_flags": flags,
            "canonical_smiles": smiles,
            "ingredient_id": None,
        })

    accepted = [row for row in provenance if row["canonical_smiles"]]
    counts = Counter(row["canonical_smiles"] for row in accepted)
    identifiers = Counter(structures[row["selected_seal_record"]][INCHI] for row in accepted)
    included = []
    for row in accepted:
        smiles = row["canonical_smiles"]
        inchi = structures[row["selected_seal_record"]][INCHI]
        if counts[smiles] > 1 or identifiers[inchi] > 1:
            row["disposition"] = "duplicate_canonical_structure"
            continue
        ingredient_id = "inchi:" + inchi
        row["ingredient_id"] = ingredient_id
        included.append((ingredient_id, smiles, row["fda"]["binary_label"]))

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "provisional.csv", ["ingredient_id", "canonical_smiles", "label"], included)
    write_jsonl(output_dir / "provenance.jsonl", provenance)
    summary = {
        "seal_doi": DOI,
        "seal_file_sha256": {file_id: digest for file_id, (digest, _) in FILES.items()},
        "fda_source_url": SOURCE_URL,
        "fda_workbook_sha256": EXPECTED_SHA256,
        "fda_rows": len(fda),
        "seal_rows": len(structures),
        "joins": {
            mode: {
                "statuses": dict(Counter(detail["status"] for detail in join.values())),
                "label_disagreement_edges": sum(len(d["label_disagreements"]) for d in join.values()),
                "rows_with_label_disagreement": sum(bool(d["label_disagreements"]) for d in join.values()),
            }
            for mode, join in (("same_field", same), ("any_field", any_field))
        },
        "dispositions": dict(Counter(row["disposition"] for row in provenance)),
        "included_fda_concerns": dict(Counter(
            row["fda"]["normalized_concern"] for row in provenance if row["ingredient_id"]
        )),
        "included_identity_review_flags": dict(Counter(
            flag for row in provenance if row["ingredient_id"] for flag in row["identity_review_flags"]
        )),
        "artifact_sha256": {
            name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
            for name in ("provisional.csv", "provenance.jsonl")
        },
    }
    (output_dir / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--seal-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        fda, _, _ = intake(args.workbook.read_bytes())
        export(fda, read_structures(args.seal_dir), args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Provisional export failed: {error}\n")


if __name__ == "__main__":
    main()
