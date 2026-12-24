from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from src.api import app
from src.predict import batch


class ServingTest(TestCase):
    def test_api_matches_batch_without_training(self):
        order = pd.read_csv("examples/orders.csv").iloc[0].to_dict()
        with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError), TestClient(app) as client:
            for known in (True, False):
                if not known:
                    order.pop("Preparation_Time_min")
                result = client.post("/predict", json=order).json()
                self.assertEqual(result["known_prep"], known)
                expected = batch(pd.DataFrame([order]), known).iloc[0]
                for key in ("eta", "lower", "upper"):
                    self.assertAlmostEqual(result[key], expected[key])
            order["Distance_km"] = -1
            self.assertEqual(client.post("/predict", json=order).status_code, 422)
