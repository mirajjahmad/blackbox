import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("bitsandbytes"), "requires requirements-qwen.txt")
class CardiotoxicityPromptTests(unittest.TestCase):
    def test_classifies_fda_cardiotoxicity_from_smiles(self):
        from qwen_cv import prompt_messages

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
