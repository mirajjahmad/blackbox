import unittest

from qwen_cv import prompt_messages


class CardiotoxicityPromptTests(unittest.TestCase):
    def test_classifies_fda_cardiotoxicity_from_smiles(self):
        smiles = "CC(=O)O"
        self.assertEqual(
            prompt_messages(smiles),
            [{
                "role": "user",
                "content": (
                    "Classify FDA drug-induced cardiotoxicity concern from the canonical SMILES. "
                    "Reply with 1 for concern or 0 for no concern.\n" + smiles
                ),
            }],
        )
