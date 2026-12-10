import unittest

from training.evaluate_image_heldout import (
    BKTree,
    calculate_fake_positive_metrics,
    validate_csv_split_rows,
)


class ImageHeldoutEvaluationTest(unittest.TestCase):
    def test_metrics_define_fake_as_positive_and_rates_correctly(self):
        metrics = calculate_fake_positive_metrics(
            labels=[0, 0, 1, 1],
            predictions=[0, 1, 0, 1],
        )
        self.assertEqual(metrics["confusion_matrix_true_fake_real_pred_fake_real"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision_fake"], 0.5)
        self.assertEqual(metrics["recall_fake"], 0.5)
        self.assertEqual(metrics["f1_fake"], 0.5)
        self.assertEqual(metrics["false_positive_rate"], 0.5)
        self.assertEqual(metrics["false_negative_rate"], 0.5)

    def test_bk_tree_queries_with_hamming_radius(self):
        tree = BKTree()
        tree.add(0)
        tree.add(0b1111)
        tree.add(0)
        self.assertTrue(tree.contains_within(0b0011, radius=2))
        self.assertFalse(tree.contains_within((1 << 64) - 1, radius=2))

    def test_csv_split_path_and_class_index_mapping(self):
        validate_csv_split_rows([
            {"path": "test/fake/f.jpg", "label_str": "fake", "label": "0"},
            {"path": "test/real/r.jpg", "label_str": "real", "label": "1"},
        ], "test")
        with self.assertRaises(ValueError):
            validate_csv_split_rows([
                {"path": "test/fake/f.jpg", "label_str": "real", "label": "1"},
            ], "test")


if __name__ == "__main__":
    unittest.main()