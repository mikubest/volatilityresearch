from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.market_data import load_market_snapshot
from model.surface import enrich_option_chain
from storage.sqlite_store import SQLiteStore, utc_now_iso


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ETF option quotes into SQLite.")
    parser.add_argument("--symbol", default="588000", help="Underlying ETF symbol, e.g. 588000.")
    parser.add_argument("--source", choices=["sample", "akshare"], default="sample", help="Market data source.")
    parser.add_argument("--db", default=str(ROOT / "storage" / "quotes.sqlite"), help="SQLite database path.")
    parser.add_argument("--risk-free-rate", type=float, default=0.018)
    parser.add_argument("--dividend-yield", type=float, default=0.0)
    parser.add_argument("--historical-volatility", type=float, default=0.28)
    parser.add_argument("--max-spread-pct", type=float, default=0.25)
    parser.add_argument("--min-volume", type=int, default=10)
    parser.add_argument("--csv", default=str(ROOT / "storage" / "latest_analysis.csv"), help="Latest CSV output path.")
    args = parser.parse_args()

    as_of = date.today()
    quote_time = utc_now_iso()
    snapshot = load_market_snapshot(args.symbol, source=args.source, as_of=as_of)
    enriched = enrich_option_chain(
        snapshot.option_chain,
        underlying_price=float(snapshot.underlying["price"]),
        as_of=as_of,
        risk_free_rate=args.risk_free_rate,
        dividend_yield=args.dividend_yield,
        historical_volatility=args.historical_volatility,
        max_spread_pct=args.max_spread_pct,
        min_volume=args.min_volume,
    )

    run_id = f"{as_of.isoformat()}-{uuid4().hex[:10]}"
    store = SQLiteStore(args.db)
    store.save_snapshot(
        run_id=run_id,
        symbol=args.symbol,
        source=snapshot.source,
        as_of=as_of.isoformat(),
        note=snapshot.note,
        underlying=snapshot.underlying,
        enriched_chain=enriched,
        quote_time=quote_time,
    )

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(csv_path, index=False, encoding="utf-8-sig")

    quality = store.data_quality_summary(args.symbol)
    print(f"Run: {run_id}")
    print(f"Source: {snapshot.source}")
    print(f"Note: {snapshot.note}")
    print(f"Contracts: {quality['contracts']}")
    print(f"Usable contracts: {quality['usable_contracts']}")
    print(f"Wrote database: {Path(args.db)}")
    print(f"Wrote CSV: {csv_path}")
    for warning in quality.get("warnings", []):
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
