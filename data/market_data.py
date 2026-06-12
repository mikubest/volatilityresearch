from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from data.sample_data import get_sample_option_chain, get_sample_underlying


@dataclass(frozen=True)
class MarketSnapshot:
    source: str
    underlying: dict[str, float | str]
    option_chain: pd.DataFrame
    note: str


def load_market_snapshot(symbol: str = "588000", source: str = "sample", as_of: date | None = None) -> MarketSnapshot:
    as_of = as_of or date.today()
    if source == "akshare":
        from data.akshare_client import get_option_chain, get_underlying_quote

        fallback = _sample_snapshot(as_of)
        notes: list[str] = []
        snapshot_source = "akshare"

        try:
            underlying = get_underlying_quote(symbol)
            notes.append("underlying=akshare")
        except Exception as exc:
            underlying = fallback.underlying
            snapshot_source = "akshare_partial"
            notes.append(f"underlying=sample ({exc})")

        try:
            option_chain = get_option_chain(symbol, as_of=as_of)
            notes.append("option_chain=akshare")
        except Exception as exc:
            option_chain = fallback.option_chain
            snapshot_source = "sample" if snapshot_source == "akshare_partial" else "akshare_partial"
            notes.append(f"option_chain=sample ({exc})")

        if snapshot_source == "akshare" and not option_chain.empty:
            note = "Loaded all market data from AkShare."
        else:
            note = "AkShare partially or fully unavailable; " + "; ".join(notes)
        return MarketSnapshot(
            source=snapshot_source,
            underlying=underlying,
            option_chain=option_chain,
            note=note,
        )
    return _sample_snapshot(as_of)


def _sample_snapshot(as_of: date) -> MarketSnapshot:
    return MarketSnapshot(
        source="sample",
        underlying=get_sample_underlying(),
        option_chain=get_sample_option_chain(as_of=as_of),
        note="Loaded built-in sample data.",
    )
