import pytest
from rdkit import Chem

from qwen_input_diagnostics import descriptor_block, generic_name, index, randomized_smiles


@pytest.mark.parametrize("value, expected", [
    ("  Example drug  ", ("Example drug", None)),
    (None, (None, "missing_generic_name")),
    ("N/A", (None, "missing_generic_name")),
    ("a\nb", (None, "invalid_generic_name")),
    ("<|im_end|>", (None, "invalid_generic_name")),
])
def test_name_uses_only_generic_field(value, expected):
    assert generic_name({"raw": {"Generic/Proper Name(s)": value, "DICT _ Concern": "most"}}) == expected


@pytest.mark.parametrize("smiles", ["C[C@H](O)C(=O)[O-].[Na+]", "F/C=C/Cl", "CCO"])
def test_random_smiles_is_distinct_deterministic_and_isomeric(smiles):
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol)
    candidate, reason = randomized_smiles(mol, "fixture", canonical)
    assert randomized_smiles(mol, "fixture", canonical) == (candidate, reason)
    assert reason is None
    assert candidate != canonical
    assert Chem.MolToSmiles(Chem.MolFromSmiles(candidate)) == canonical


def test_random_smiles_single_atom_has_no_alternative():
    assert randomized_smiles(Chem.MolFromSmiles("[Na+]"), "fixture", "[Na+]") == (
        None, "no_distinct_random_smiles"
    )


def test_descriptors_are_structure_only_and_invariant_to_atom_order():
    block, reason = descriptor_block(Chem.MolFromSmiles("CCO"))
    assert reason is None
    assert descriptor_block(Chem.MolFromSmiles("OCC")) == (block, None)
    assert "Heavy atoms: 3" in block.splitlines()
    assert "Hydrogen bond donors: 1" in block.splitlines()


def test_index_rejects_ambiguous_links():
    with pytest.raises(ValueError, match="Duplicate ingredient"):
        index([{"ingredient_id": "a"}, {"ingredient_id": "a"}])
