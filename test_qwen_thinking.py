import unittest

from qwen_thinking import completion, select_ids, summarize


class ThinkingEvaluationTests(unittest.TestCase):
    def test_sampling_ignores_order_and_pilot_is_nested(self):
        folds = {fold: [f"{fold}-{i}" for i in range(20)] for fold in range(1, 6)}
        full = select_ids(folds)
        self.assertEqual(full, select_ids({f: reversed(ids) for f, ids in folds.items()}))
        self.assertEqual(select_ids(folds, pilot=True), {f: ids[:1] for f, ids in full.items()})
        for fold, ids in full.items():
            self.assertEqual(len(set(ids)), 10)
            self.assertTrue(set(ids).issubset(folds[fold]))

    def test_completion_distinguishes_terminal_conditions(self):
        cases = {
            (1, 4, 2): "complete",
            (1, 4, 4): "token_budget",
            (1, 4, 3): "stopped_before_closure",
            (4, 2): "invalid_thinking_boundary",
            (1, 1, 2): "invalid_thinking_boundary",
        }
        for tokens, status in cases.items():
            with self.subTest(tokens=tokens):
                self.assertEqual(completion(tokens, 1, 2, {2, 3}, 3), status)

    def test_metrics_pair_identical_rows_and_count_incomplete(self):
        complete = dict(label=1, status="complete", base={"p1": 0.5}, thinking={"p1": 0.75})
        incomplete = dict(label=0, status="token_budget", base={"p1": 0.75}, thinking=None)
        summary = summarize([complete, incomplete])
        self.assertEqual(summary["status_counts"], {"complete": 1, "token_budget": 1})
        self.assertEqual(summary["base_all"]["n"], 2)
        self.assertEqual(summary["base_paired"]["n"], 1)
        self.assertIsNone(summary["thinking_paired"]["auroc"])
        self.assertEqual(summary["thinking_paired"]["brier"], 0.0625)
        self.assertIsNone(summarize([incomplete])["thinking_paired"])


if __name__ == "__main__":
    unittest.main()
