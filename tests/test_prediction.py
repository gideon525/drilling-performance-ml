import unittest

from src.predict import predict_rop


class PredictionTests(unittest.TestCase):
    def test_missing_inputs_are_rejected(self):
        incomplete_inputs = {
            "Weight on Bit kkgf": 10.0
        }

        # The function must reject an incomplete request.
        with self.assertRaisesRegex(ValueError, "Missing inputs"):
            predict_rop(incomplete_inputs)


if __name__ == "__main__":
    unittest.main()