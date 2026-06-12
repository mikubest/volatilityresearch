import tempfile
import unittest
from datetime import date
from pathlib import Path

from data.sample_data import get_sample_option_chain, get_sample_underlying
from model.surface import enrich_option_chain
from model.volatility import add_realized_volatility
from storage.sqlite_store import SQLiteStore


class TestSQLiteStore(unittest.TestCase):
    def test_save_and_read_latest_metrics(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "quotes.sqlite"
            store = SQLiteStore(db_path)
            underlying = get_sample_underlying()
            enriched = enrich_option_chain(
                get_sample_option_chain(as_of=date.today()),
                underlying_price=float(underlying["price"]),
                as_of=date.today(),
            )
            store.save_snapshot(
                run_id="test-run",
                symbol="588000",
                source="sample",
                as_of=date.today().isoformat(),
                note="unit test",
                underlying=underlying,
                enriched_chain=enriched,
                quote_time="2026-06-02T00:00:00+00:00",
            )

            latest = store.latest_option_metrics("588000")
            summary = store.data_quality_summary("588000")

            self.assertEqual(len(latest), len(enriched))
            self.assertEqual(summary["contracts"], len(enriched))
            self.assertGreater(summary["usable_contracts"], 0)

    def test_save_underlying_history(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "quotes.sqlite"
            store = SQLiteStore(db_path)
            prices = add_realized_volatility(
                __import__("pandas").DataFrame(
                    {
                        "symbol": ["588000"] * 80,
                        "date": __import__("pandas").date_range("2026-01-01", periods=80),
                        "close": [1.0 + i * 0.001 for i in range(80)],
                    }
                )
            )
            store.save_underlying_history(prices, prices)
            latest = store.latest_volatility_metrics("588000")
            self.assertEqual(latest["symbol"], "588000")
            self.assertIn("hv_20d", latest)
            self.assertIn("future_1d_return", latest)
            self.assertIn("future_5d_return", latest)
            self.assertIn("kmeans_vol_regime", latest)
            self.assertIn("directional_kmeans_regime", latest)


if __name__ == "__main__":
    unittest.main()
