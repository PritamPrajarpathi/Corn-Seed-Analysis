import tempfile
import unittest
from pathlib import Path
import numpy as np
from reporting import classification_metrics, save_training_history, write_evaluation


class ReportingTests(unittest.TestCase):
    def test_known_multiclass_counts(self):
        matrix=np.array([[385,2,13],[3,751,46],[1,0,799]])
        pairs=[(a,p) for a in range(3) for p in range(3) for _ in range(matrix[a,p])]
        actual,predicted=zip(*pairs)
        r=classification_metrics(actual,predicted,["Broken","Discolored","Healthy"])
        self.assertEqual(r["confusion_matrix"],matrix.tolist())
        self.assertEqual(r["correct"],1935)
        self.assertAlmostEqual(r["accuracy"],.9675)
        self.assertAlmostEqual(r["per_class"][1]["recall"],751/800)
        self.assertAlmostEqual(r["per_class"][2]["precision"],799/858)
        self.assertAlmostEqual(r["weighted_average"]["recall"],r["accuracy"])

    def test_missing_class_is_explicit_zero(self):
        r=classification_metrics([0,0],[0,0],["a","b"])
        self.assertEqual(r["per_class"][1]["support"],0)
        self.assertEqual(r["per_class"][1]["f1"],0)
        self.assertEqual(r["macro_average"]["recall"],.5)

    def test_rejects_bad_labels_and_probabilities(self):
        with self.assertRaises(ValueError):classification_metrics([],[],["a"])
        with self.assertRaises(ValueError):classification_metrics([0],[2],["a","b"])
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):write_evaluation([0],[[.2,.2]],["a","b"],["x"],t)

    def test_history_requires_measured_consistent_series(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):save_training_history({},t)
            with self.assertRaises(ValueError):save_training_history({"loss":[1, .5],"accuracy":[.7]},t)

    def test_export_has_no_fabricated_curves(self):
        with tempfile.TemporaryDirectory() as t:
            write_evaluation([0,1],[[.9,.1],[.2,.8]],["a","b"],["x","y"],t)
            for name in ["accuracy.png","class_metrics.png","confusion_matrix.png","confusion_matrix_normalized.png","metrics.json","report.html"]:
                self.assertTrue((Path(t)/name).is_file(),name)
            self.assertFalse((Path(t)/"training_curves.png").exists())


if __name__=="__main__":unittest.main()
