"""Regression tests for evaluation label alignment."""
import unittest

import numpy as np

from src.evaluation.metrics import ModelEvaluator


class EvaluationLabelTests(unittest.TestCase):
    def test_missing_middle_class_preserves_report_and_confusion_axes(self):
        evaluator = ModelEvaluator()
        names = ["apple", "banana", "carrot"]
        result = evaluator.compute_metrics(np.array([0, 0, 2]), np.array([0, 2, 2]), names)
        self.assertEqual(result["num_classes"], 3)
        self.assertEqual(result["num_samples"], 3)
        self.assertEqual(result["per_class"]["banana"]["support"], 0)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 1], [0, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(result["macro_f1"], 4 / 9)
        self.assertAlmostEqual(result["macro_f1"], result["per_class"]["macro avg"]["f1-score"])
        pairs = evaluator.find_most_confused_pairs(np.array(result["confusion_matrix"]), names)
        self.assertEqual(pairs, [{
            "true_class": "apple", "predicted_class": "carrot",
            "count": 1, "true_index": 0, "pred_index": 2,
        }])

    def test_out_of_range_ids_are_not_silently_dropped(self):
        for truth, pred, label in [([0], [2], 2), ([-1], [0], -1)]:
            with self.subTest(truth=truth, pred=pred):
                with self.assertRaisesRegex(ValueError, rf"without a class name: \[{label}\]"):
                    ModelEvaluator().compute_metrics(np.array(truth), np.array(pred), ["apple", "banana"])

    def test_unnamed_class_count_includes_prediction_only_labels(self):
        result = ModelEvaluator().compute_metrics(np.array([0, 0]), np.array([0, 2]))
        self.assertEqual(result["num_classes"], 2)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 0]])

    def test_complete_named_split_keeps_metrics(self):
        result = ModelEvaluator().compute_metrics(np.array([0, 1]), np.array([0, 1]), ["apple", "banana"])
        self.assertEqual(result["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
