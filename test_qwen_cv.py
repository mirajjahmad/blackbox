import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("bitsandbytes"), "requires requirements-qwen.txt")
class CardiotoxicityPromptTests(unittest.TestCase):
    def test_digit_and_end_have_separate_causal_targets(self):
        import torch
        from types import SimpleNamespace
        from qwen_cv import answer_loss

        scores = torch.zeros(1, 2, 8, requires_grad=True)

        def model(input_ids, logits_to_keep):
            self.assertEqual(input_ids.tolist(), [[4, 5, 1]])
            self.assertEqual(logits_to_keep, 2)
            return SimpleNamespace(logits=scores)

        answer_loss(model, [4, 5], torch.tensor([1, 7])).backward()
        self.assertEqual(scores.grad.argmin(dim=-1).tolist(), [[1, 7]])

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
