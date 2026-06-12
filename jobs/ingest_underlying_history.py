from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.underlying_history import get_underlying_history
from model.volatility import add_realized_volatility, latest_vol_summary
from storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest underlying ETF history and compute realized volatility.")
    parser.add_argument("--symbol", default="588000")
    parser.add_argument("--start-date", default="20220101")
    parser.add_argument("--end-date", default=date.today().strftime("%Y%m%d"))
    parser.add_argument("--db", default=str(ROOT / "storage" / "quotes.sqlite"))
    parser.add_argument("--csv", default=str(ROOT / "storage" / "underlying_volatility.csv"))
    args = parser.parse_args()

    prices = get_underlying_history(args.symbol, start_date=args.start_date, end_date=args.end_date)
    vol = add_realized_volatility(prices)
    store = SQLiteStore(args.db)
    store.save_underlying_history(prices, vol)

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    vol.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = latest_vol_summary(vol)
    print(f"Symbol: {args.symbol}")
    print(f"Rows: {len(vol)}")
    print(f"Latest date: {summary.get('date')}")
    print(f"Close: {_fmt(summary.get('close'))}")
    print(f"HV 20d: {_fmt_pct(summary.get('hv_20d'))}")
    print(f"EWMA vol: {_fmt_pct(summary.get('ewma_vol'))}")
    print(f"GARCH(1,1) vol: {_fmt_pct(summary.get('garch11_vol'))}")
    print(f"Quantile regime: {summary.get('vol_regime')}")
    print(f"KMeans regime: {summary.get('kmeans_vol_regime')}")
    print(f"Directional KMeans regime: {summary.get('directional_kmeans_regime')}")
    print(f"Wrote database: {Path(args.db)}")
    print(f"Wrote CSV: {csv_path}")


def _fmt(value: object) -> str:
    return "N/A" if value is None else f"{float(value):.4f}"


def _fmt_pct(value: object) -> str:
    return "N/A" if value is None else f"{float(value) * 100:.2f}%"


if __name__ == "__main__":
    main()
