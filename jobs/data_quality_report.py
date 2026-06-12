from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.sqlite_store import SQLiteStore


QUALITY_LABELS = {
    "可判断": "usable",
    "无有效买卖价": "no_valid_bid_ask",
    "买卖价异常": "bad_bid_ask",
    "买卖价差过大": "wide_spread",
    "成交量过低": "low_volume",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Print data quality summary from SQLite.")
    parser.add_argument("--symbol", default="588000")
    parser.add_argument("--db", default=str(ROOT / "storage" / "quotes.sqlite"))
    args = parser.parse_args()

    store = SQLiteStore(args.db)
    summary = store.data_quality_summary(args.symbol)
    print(f"Symbol: {summary['symbol']}")
    print(f"Contracts: {summary['contracts']}")
    print(f"Usable contracts: {summary['usable_contracts']}")
    print("Quote quality:")
    for key, value in summary.get("quality_counts", {}).items():
        print(f"  {QUALITY_LABELS.get(str(key), str(key))}: {value}")
    iv_status_counts = summary.get("iv_status_counts", {})
    if iv_status_counts:
        print("IV status:")
        for key, value in iv_status_counts.items():
            print(f"  {key}: {value}")
    warnings = summary.get("warnings", [])
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("Warnings: none")


if __name__ == "__main__":
    main()
