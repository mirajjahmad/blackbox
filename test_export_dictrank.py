import csv
import json

from rdkit import Chem

from export_dictrank import ACTIVE, CONCERN, GENERIC, INCHI, SMILES, TRADE, candidate, export


def test_export_uses_fda_labels_and_full_workbook_for_uniqueness(tmp_path):
    def names(trade, active):
        return {TRADE: trade, GENERIC: active, ACTIVE: active}

    def row(row_id, trade, active, concern, label):
        return {"row_id": row_id, "raw": names(trade, active),
                "normalized_concern": concern, "binary_label": label}

    def structure(trade, active, smiles):
        return {**names(trade, active), CONCERN: "less", SMILES: smiles,
                INCHI: Chem.MolToInchi(Chem.MolFromSmiles(smiles))}

    fda = [
        row("a", "Brand A", "Example A", "no", 0),
        row("b", "Brand B", "Example B", "most", 1),
        row("c", "Example B", "Unrelated", "ambiguous", None),
    ]
    structures = {
        ("1", 2): structure("Brand A", "Example A", "CCO"),
        ("1", 3): structure("Brand B", "Example B", "CCCO"),
    }
    output = tmp_path / "export"
    export(fda, structures, output)

    with (output / "provisional.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 1
    assert records[0]["label"] == "0"
    provenance = [json.loads(line) for line in
                  (output / "provenance.jsonl").read_text(encoding="utf-8").splitlines()]
    assert provenance[0]["same_field"]["label_disagreements"] == [["1", 2]]
    assert provenance[1]["same_field"]["status"] == "candidate"
    assert provenance[1]["disposition"] == "cross_field_conflict"
    assert provenance[2]["disposition"] == "ambiguous_fda_label"


def test_candidate_rejects_name_lists_and_malformed_structures():
    names = {TRADE: "Brand", GENERIC: "Example", ACTIVE: "Example"}
    assert candidate({**names, ACTIVE: "Example ＋ Else"}, names)[0] == (
        "possible_combination_or_name_list"
    )
    assert candidate(names, {**names, ACTIVE: "N/A"})[0] == "unresolved_active_name"
    assert candidate(names, {**names, ACTIVE: "Other"})[0] == "active_name_mismatch"
    assert candidate(names, {**names, SMILES: "CCO name"})[0] == "invalid_structure"
    assert candidate(names, {**names, SMILES: "CCO.O"})[0] == "disconnected_structure"
    assert candidate(names, {**names, SMILES: "CCO", INCHI: "bad"})[0] == (
        "structure_identifier_mismatch"
    )
