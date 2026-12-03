import json
from pathlib import Path
import unittest

import numpy as np

from src.predict import predict_rop


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        limits = json.loads(
            (root / "models/rop_input_ranges.json").read_text(
                encoding="utf-8"
            )
        )
        cls.ranges = limits["ranges"]

    def make_inputs(self):
        # Use values inside each measurement's allowed range.
        return {
            feature: (bounds["min"] + bounds["max"]) / 2
            for feature, bounds in self.ranges.items()
        }

    def test_missing_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing inputs"):
            predict_rop({"Weight on Bit kkgf": 10.0})

    def test_boundary_value_is_accepted(self):
        inputs = self.make_inputs()
        feature = "Weight on Bit kkgf"
        inputs[feature] = self.ranges[feature]["max"]

        result = predict_rop(inputs)

        self.assertTrue(
            np.isfinite(result["predicted_rop_m_per_h"])
        )

    def test_out_of_range_input_is_rejected(self):
        inputs = self.make_inputs()
        feature = "Weight on Bit kkgf"
        inputs[feature] = self.ranges[feature]["max"] + 1.0

        with self.assertRaisesRegex(
            ValueError, "outside the training range"
        ):
            predict_rop(inputs)


if __name__ == "__main__":
    unittest.main()