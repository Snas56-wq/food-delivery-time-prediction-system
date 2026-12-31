"""Small unit tests for the reusable data-preparation functions."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.pipeline_utils import load_and_prepare_data, parse_order_hour


class PipelineUtilsTests(unittest.TestCase):
    def test_parse_order_hour(self):
        result = parse_order_hour(pd.Series(["08:45", "21:10", "NaN", "invalid"]))
        self.assertEqual(result.iloc[0], 8)
        self.assertEqual(result.iloc[1], 21)
        self.assertTrue(pd.isna(result.iloc[2]))
        self.assertTrue(pd.isna(result.iloc[3]))

    def test_target_leakage_feature_is_excluded(self):
        frame = pd.DataFrame({
            "distance_km": [2.5, 4.0, 6.0],
            "Weather_conditions": ["Sunny", "Fog", "Cloudy"],
            "Road_traffic_density": ["Low", "Jam", "Medium"],
            "Time_taken (min)": [15, 32, 24],
            "delivery_speed": ["Fast", "Slow", "Average"],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.csv"
            frame.to_csv(path, index=False)
            cleaned, X, y, numeric, categorical, target, summary = load_and_prepare_data(path)
        self.assertEqual(target, "Time_taken (min)")
        self.assertNotIn("delivery_speed", X.columns)
        self.assertEqual(len(X), 3)
        self.assertEqual(len(y), 3)
        self.assertIn("distance_km", numeric)
        self.assertIn("Weather_conditions", categorical)


if __name__ == "__main__":
    unittest.main()
