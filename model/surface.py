from __future__ import annotations

from datetime import date

import pandas as pd

from model.bs import price_with_greeks
from model.implied_vol import implied_volatility, implied_volatility_status


def enrich_option_chain(
    chain: pd.DataFrame,
    *,
    underlying_price: float,
    as_of: date | None = None,
    risk_free_rate: float = 0.018,
    dividend_yield: float = 0.0,
    historical_volatility: float = 0.28,
    max_spread_pct: float = 0.25,
    min_volume: int = 10,
) -> pd.DataFrame:
    as_of = as_of or date.today()
    frame = chain.copy()
    frame["expiry"] = pd.to_datetime(frame["expiry"]).dt.date
    frame["days_to_expiry"] = frame["expiry"].apply(lambda x: max((x - as_of).days, 0))
    frame["T"] = frame["days_to_expiry"].clip(lower=1) / 365.0
    frame["mid"] = (frame["bid"].astype(float) + frame["ask"].astype(float)) / 2.0
    frame["spread"] = frame["ask"].astype(float) - frame["bid"].astype(float)
    frame["spread_pct"] = frame["spread"] / frame["mid"].where(frame["mid"] > 0)
    frame["quote_quality"] = frame.apply(
        lambda row: quote_quality(row, max_spread_pct=max_spread_pct, min_volume=min_volume), axis=1
    )

    ivs: list[float | None] = []
    iv_statuses: list[str] = []
    theoretical: list[float | None] = []
    deltas: list[float | None] = []
    gammas: list[float | None] = []
    vegas: list[float | None] = []
    thetas: list[float | None] = []

    for _, row in frame.iterrows():
        iv = implied_volatility(
            row["option_type"],
            float(row["mid"]),
            underlying_price,
            float(row["strike"]),
            float(row["T"]),
            risk_free_rate,
            dividend_yield,
        )
        iv_statuses.append(
            implied_volatility_status(
                row["option_type"],
                float(row["mid"]),
                underlying_price,
                float(row["strike"]),
                float(row["T"]),
                risk_free_rate,
                dividend_yield,
            )
        )
        sigma = iv or historical_volatility
        result = price_with_greeks(
            row["option_type"],
            underlying_price,
            float(row["strike"]),
            float(row["T"]),
            risk_free_rate,
            dividend_yield,
            sigma,
        )
        ivs.append(iv)
        theoretical.append(result.price)
        deltas.append(result.greeks.delta)
        gammas.append(result.greeks.gamma)
        vegas.append(result.greeks.vega)
        thetas.append(result.greeks.theta)

    frame["iv"] = ivs
    frame["iv_status"] = iv_statuses
    frame["theoretical_price"] = theoretical
    frame["delta"] = deltas
    frame["gamma"] = gammas
    frame["vega"] = vegas
    frame["theta"] = thetas
    frame["valuation_gap"] = frame["mid"] - frame["theoretical_price"]
    frame["valuation_gap_pct"] = frame["valuation_gap"] / frame["theoretical_price"].where(frame["theoretical_price"] > 0)
    frame = add_atm_iv_and_labels(frame, historical_volatility=historical_volatility)
    return frame


def quote_quality(row: pd.Series, *, max_spread_pct: float, min_volume: int) -> str:
    if float(row.get("bid", 0.0)) <= 0 or float(row.get("ask", 0.0)) <= 0:
        return "无有效买卖价"
    if float(row.get("ask", 0.0)) < float(row.get("bid", 0.0)):
        return "买卖价异常"
    if pd.notna(row.get("spread_pct")) and float(row["spread_pct"]) > max_spread_pct:
        return "买卖价差过大"
    if int(row.get("volume", 0)) < min_volume:
        return "成交量过低"
    return "可判断"


def add_atm_iv_and_labels(frame: pd.DataFrame, *, historical_volatility: float) -> pd.DataFrame:
    out = frame.copy()
    out["atm_iv"] = None
    for expiry, group in out.groupby("expiry"):
        valid = group[group["iv"].notna()]
        if valid.empty:
            continue
        atm_idx = (valid["strike"] - valid["strike"].median()).abs().idxmin()
        atm_iv = float(valid.loc[atm_idx, "iv"])
        out.loc[out["expiry"] == expiry, "atm_iv"] = atm_iv

    out["iv_vs_atm"] = out["iv"] - out["atm_iv"].astype(float)
    out["iv_vs_hv"] = out["iv"] - historical_volatility
    out["diagnosis"] = out.apply(_diagnosis_label, axis=1)
    return out


def _diagnosis_label(row: pd.Series) -> str:
    if row["quote_quality"] != "可判断" or pd.isna(row["iv"]):
        return "报价质量差，不适合判断"
    if row["spread_pct"] > 0.18:
        return "报价偏宽，谨慎判断"
    if row["iv_vs_atm"] > 0.04 and row["iv_vs_hv"] > 0.04:
        return "相对偏贵"
    if row["iv_vs_atm"] < -0.04 and row["iv_vs_hv"] < -0.04:
        return "相对偏便宜"
    return "接近合理区间"


def pivot_surface(frame: pd.DataFrame, value: str, option_type: str | None = None) -> pd.DataFrame:
    data = frame if option_type is None else frame[frame["option_type"] == option_type]
    return data.pivot_table(index="strike", columns="expiry", values=value, aggfunc="mean").sort_index()
