from pathlib import Path
import unittest

import joblib


class ModelPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.package = joblib.load(
            root / "models" / "rop_random_forest.joblib"
        )

    def test_feature_names_and_order_match(self):
        model = self.package["model"]
        saved_features = self.package["features"]

        self.assertEqual(
            list(model.feature_names_in_),
            saved_features,
            "Saved input names or order differ from the trained model.",
        )
        self.assertEqual(model.n_features_in_, len(saved_features))

    def test_training_and_test_wells_are_separate(self):
        training = set(self.package["training_wells"])
        testing = set(self.package["test_wells"])

        self.assertTrue(training, "Training well list is empty.")
        self.assertTrue(testing, "Test well list is empty.")
        self.assertFalse(
            training & testing,
            "A well appears in both training and test lists.",
        )


if __name__ == "__main__":
    unittest.main()