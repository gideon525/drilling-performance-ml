import json
from pathlib import Path
import math

import unittest

from fastapi.testclient import TestClient

from src.api import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_incomplete_prediction_returns_422(self):
        response = self.client.post(
            "/predict",
            json={
                "inputs": {
                    "Weight on Bit kkgf": 10.0
                }
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn(
            "Missing inputs",
            response.json()["detail"],
        )

    def test_complete_prediction_returns_200(self):
        root = Path(__file__).resolve().parents[1]
        limits = json.loads(
            (root / "models/rop_input_ranges.json").read_text(
                encoding="utf-8"
            )
        )

        # Artificial inputs for checking API behavior only.
        inputs = {
            feature: (bounds["min"] + bounds["max"]) / 2
            for feature, bounds in limits["ranges"].items()
        }

        response = self.client.post(
            "/predict",
            json={"inputs": inputs},
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(
            result["model_version"],
            limits["model_version"],
        )
        self.assertTrue(
            math.isfinite(result["predicted_rop_m_per_h"])
        )

if __name__ == "__main__":
    unittest.main()