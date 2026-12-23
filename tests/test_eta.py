import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import PREP, TARGET, predict, radius, split
from src.train import metrics


class TestETA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(Path("configs/eta.json").read_text())
        cls.data = pd.read_csv("Food_Delivery_Times.csv")
        cls.fit, cls.cal, cls.test = split(cls.data, cls.cfg)

    def forecast(self, frame, cal=None):
        return predict(self.fit, self.cal if cal is None else cal,
                       frame, False, "ridge", self.cfg)

    def test_partitions_keep_all_orders_and_raw_targets(self):
        rows = pd.concat([self.fit, self.cal, self.test]).sort_index()
        self.assertEqual([len(self.fit), len(self.cal), len(self.test)], [600, 200, 200])
        pd.testing.assert_frame_equal(rows, self.data)

    def test_duplicate_id_rejected(self):
        with self.assertRaises(ValueError):
            split(pd.concat([self.data, self.data.head(1)]), self.cfg)

    def test_test_labels_identifiers_and_prep_are_invisible(self):
        original = self.forecast(self.test)
        changed = self.test.drop(columns=[TARGET, "Order_ID", PREP])
        pd.testing.assert_frame_equal(original, self.forecast(changed))

    def test_calibration_only_changes_width(self):
        original = self.forecast(self.test)
        changed = self.forecast(self.test, self.cal.assign(Delivery_Time_min=999))
        pd.testing.assert_series_equal(original.eta, changed.eta)
        self.assertTrue((changed.upper > original.upper).all())

    def test_missing_values_and_unknown_category(self):
        frame = self.test.head(3).assign(Weather="Unknown", Courier_Experience_yrs=np.nan)
        self.assertTrue(np.isfinite(self.forecast(frame)).all().all())

    def test_rank(self):
        self.assertEqual(radius(np.arange(-9, 0), .9), 9)
        with self.assertRaises(ValueError):
            radius([1, 2], .99)

    def test_metrics(self):
        result = metrics(pd.DataFrame({TARGET: [10, 20], "eta": [8, 24],
                                       "lower": [6, 22], "upper": [10, 26]}))
        self.assertEqual((result["mae"], result["bias"], result["coverage"]), (3, 1, .5))
