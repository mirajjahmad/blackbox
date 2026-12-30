import unittest
from collections import Counter

from qwen_sampling_experiment import training_sample
from qwen_sampling_generation import compare_seeds, summarize


class QwenSamplingTest(unittest.TestCase):
    def test_sampling_preserves_update_budget(self):
        pool = [(str(i), int(i >= 2)) for i in range(21)]
        self.assertEqual(training_sample(pool, "natural", 5070, 1), pool)
        balanced = training_sample(pool, "balanced", 5070, 1)
        self.assertEqual(balanced, training_sample(pool, "balanced", 5070, 1))
        self.assertNotEqual(balanced, training_sample(pool, "balanced", 5071, 1))
        self.assertEqual(len(balanced), len(pool))
        self.assertEqual(sorted(Counter(row[1] for row in balanced).values()), [10, 11])
        self.assertLess(len(set(balanced)), len(balanced))
        self.assertTrue(set(balanced).issubset(pool))

    def test_matches_only_valid_generated_answers(self):
        rows = [dict(ingredient_id=str(i), fold=1, label=label,
                     natural={"status": natural}, balanced={"status": balanced})
                for i, (label, natural, balanced) in enumerate([
                    (0, "1", "0"), (1, "1", "1"), (1, "1", "limit"), (0, "invalid", "0"),
                ])]
        summary = summarize(rows)
        self.assertEqual(summary["coverage"]["natural"]["fraction"], 0.75)
        self.assertTrue(summary["coverage"]["natural"]["constant"])
        self.assertEqual(summary["matched"]["n"], 2)
        self.assertEqual(summary["matched"]["scores"]["natural"]["balanced_accuracy"], 0.5)
        self.assertEqual(summary["matched"]["scores"]["balanced"]["balanced_accuracy"], 1)
        self.assertEqual(summary["constants"]["0"]["full"]["balanced_accuracy"], 0.5)
        self.assertEqual(compare_seeds(rows, rows)["flips"], {"natural": 0, "balanced": 0})
