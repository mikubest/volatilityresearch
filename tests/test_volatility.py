import unittest

import math

import pandas as pd

from model.volatility import add_realized_volatility, latest_vol_summary, volatility_state_summary, welch_t_test_by_state


class TestVolatility(unittest.TestCase):
    def test_realized_volatility_columns(self):
        prices = pd.DataFrame(
            {
                "symbol": ["588000"] * 80,
                "date": pd.date_range("2026-01-01", periods=80),
                "close": [1.0 + i * 0.002 for i in range(80)],
            }
        )
        vol = add_realized_volatility(prices)
        summary = latest_vol_summary(vol)

        self.assertIn("hv_20d", vol.columns)
        self.assertIn("ewma_vol", vol.columns)
        self.assertIn("garch11_vol", vol.columns)
        self.assertIn("vol_percentile", vol.columns)
        self.assertIn("vol_regime", vol.columns)
        self.assertIn("future_1d_return", vol.columns)
        self.assertIn("future_5d_return", vol.columns)
        self.assertIn("kmeans_vol_regime", vol.columns)
        self.assertIn("directional_kmeans_regime", vol.columns)
        self.assertEqual(summary["symbol"], "588000")
        self.assertIsNotNone(summary["hv_20d"])
        self.assertIsNotNone(summary["ewma_vol"])
        self.assertIn(summary["vol_regime"], {"low_vol", "neutral_vol", "high_vol"})
        self.assertIn(summary["kmeans_vol_regime"], {"low_vol", "neutral_vol", "high_vol"})
        self.assertTrue(str(summary["directional_kmeans_regime"]).endswith("_vol"))

    def test_kmeans_state_summary_and_test(self):
        closes = []
        price = 1.0
        for i in range(120):
            move = 0.001 if i < 40 else (0.015 * math.sin(i) if i < 80 else -0.012 * math.sin(i))
            price *= 1.0 + move
            closes.append(price)
        prices = pd.DataFrame(
            {
                "symbol": ["588000"] * len(closes),
                "date": pd.date_range("2026-01-01", periods=len(closes)),
                "close": closes,
            }
        )

        vol = add_realized_volatility(prices)
        summary = volatility_state_summary(vol, state_col="kmeans_vol_regime", forward_return_col="future_1d_return")
        test = welch_t_test_by_state(
            vol,
            state_col="kmeans_vol_regime",
            left_state="high_vol",
            right_state="low_vol",
            forward_return_col="future_1d_return",
        )

        self.assertFalse(summary.empty)
        self.assertIn("expected_5d_return", summary.columns)
        self.assertGreaterEqual(int(summary["count"].sum()), 1)
        self.assertNotIn("missing_columns", str(test.get("error")))


if __name__ == "__main__":
    unittest.main()
