from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from data.akshare_client import AkShareUnavailable, _require_akshare


def get_underlying_history(
    symbol: str = "588000",
    *,
    start_date: str = "20220101",
    end_date: str | None = None,
    adjust: str = "qfq",
) -> pd.DataFrame:
    ak = _require_akshare()
    end_date = end_date or date.today().strftime("%Y%m%d")
    errors: list[str] = []

    loaders = [
        ("fund_etf_hist_em", lambda: ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=start_date, end_date=end_date, adjust=adjust)),
        ("fund_etf_hist_sina", lambda: ak.fund_etf_hist_sina(symbol=f"sh{symbol}")),
    ]
    for name, loader in loaders:
        if not hasattr(ak, name):
            errors.append(f"{name}=not_available")
            continue
        try:
            frame = _normalize_history(loader(), symbol=symbol)
            frame = frame[(frame["date"] >= pd.to_datetime(start_date)) & (frame["date"] <= pd.to_datetime(end_date))]
            if not frame.empty:
                return frame
        except Exception as exc:  # pragma: no cover - external API
            errors.append(f"{name}={exc}")

    raise AkShareUnavailable(f"Could not load underlying history for {symbol}: {'; '.join(errors)}")


def _normalize_history(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    frame = raw.copy()
    frame.columns = [str(col).strip() for col in frame.columns]
    mapping = {
        "日期": "date",
        "date": "date",
        "开盘": "open",
        "open": "open",
        "收盘": "close",
        "close": "close",
        "最高": "high",
        "high": "high",
        "最低": "low",
        "low": "low",
        "成交量": "volume",
        "volume": "volume",
        "成交额": "amount",
        "amount": "amount",
    }
    frame = frame.rename(columns={col: mapping[col] for col in frame.columns if col in mapping})
    required = {"date", "close"}
    if not required.issubset(frame.columns):
        raise ValueError(f"history fields missing: required={required}, columns={list(frame.columns)}")

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = symbol
    keep = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]
    for col in keep:
        if col not in frame.columns:
            frame[col] = None
    return frame[keep].dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
