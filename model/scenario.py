from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from model.bs import price_with_greeks


DEFAULT_UNDERLYING_MOVES = [-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05]
DEFAULT_IV_SHIFTS = [-0.10, -0.05, 0.0, 0.05, 0.10]


@dataclass(frozen=True)
class Position:
    contract_code: str
    entry_price: float
    quantity: int
    side: str = "long"


def scenario_matrix(
    contract: pd.Series,
    *,
    underlying_price: float,
    position: Position | None = None,
    as_of: date | None = None,
    risk_free_rate: float = 0.018,
    dividend_yield: float = 0.0,
    underlying_moves: list[float] | None = None,
    iv_shifts: list[float] | None = None,
    time_labels: dict[str, int] | None = None,
) -> pd.DataFrame:
    as_of = as_of or date.today()
    underlying_moves = underlying_moves or DEFAULT_UNDERLYING_MOVES
    iv_shifts = iv_shifts or DEFAULT_IV_SHIFTS
    time_labels = time_labels or {"今天": 0, "明天": 1, "到期前5天": max(int(contract["days_to_expiry"]) - 5, 0), "临近到期": max(int(contract["days_to_expiry"]) - 1, 0)}

    base_iv = float(contract["iv"]) if pd.notna(contract["iv"]) else 0.30
    expiry = pd.to_datetime(contract["expiry"]).date()
    rows: list[dict[str, float | str]] = []
    multiplier = 1 if not position or position.side == "long" else -1
    quantity = position.quantity if position else 1
    entry_price = position.entry_price if position else float(contract["mid"])

    for time_label, elapsed_days in time_labels.items():
        scenario_date = as_of + timedelta(days=elapsed_days)
        T = max((expiry - scenario_date).days, 1) / 365.0
        for move in underlying_moves:
            shifted_S = underlying_price * (1.0 + move)
            for iv_shift in iv_shifts:
                sigma = max(base_iv + iv_shift, 0.0001)
                result = price_with_greeks(
                    contract["option_type"],
                    shifted_S,
                    float(contract["strike"]),
                    T,
                    risk_free_rate,
                    dividend_yield,
                    sigma,
                )
                pnl = (result.price - entry_price) * quantity * multiplier
                rows.append(
                    {
                        "time_label": time_label,
                        "underlying_move": move,
                        "iv_shift": iv_shift,
                        "underlying_price": shifted_S,
                        "sigma": sigma,
                        "price": result.price,
                        "pnl": pnl,
                        "delta": result.greeks.delta,
                        "gamma": result.greeks.gamma,
                        "vega": result.greeks.vega,
                        "theta": result.greeks.theta,
                    }
                )
    return pd.DataFrame(rows)


def diagnose_position(contract: pd.Series, position: Position, *, underlying_change_pct: float | None = None) -> dict[str, object]:
    current_value = float(contract["mid"]) * position.quantity
    entry_value = position.entry_price * position.quantity
    multiplier = 1 if position.side == "long" else -1
    pnl = (current_value - entry_value) * multiplier

    reasons: list[str] = []
    if contract["quote_quality"] != "可判断":
        reasons.append(f"报价质量为“{contract['quote_quality']}”，短时价格可能不能代表真实可成交价。")
    if pd.notna(contract["spread_pct"]) and float(contract["spread_pct"]) > 0.12:
        reasons.append("买卖价差偏宽，最新价或中间价容易显得不动。")
    if abs(float(contract["delta"])) < 0.25:
        reasons.append("Delta 较低，标的初段变化对期权价格传导有限。")
    if float(contract["gamma"]) > 3.0:
        reasons.append("Gamma 较高，标的继续同向移动后价格弹性可能明显放大。")
    if float(contract["theta"]) < -0.001:
        reasons.append("Theta 为负，时间流逝会持续抵消方向收益。")
    if pd.notna(contract["iv_vs_atm"]) and float(contract["iv_vs_atm"]) < -0.02:
        reasons.append("该合约 IV 低于同期限平值 IV，之前可能受到 IV 压制。")
    if underlying_change_pct is not None and underlying_change_pct < 0 and contract["option_type"] == "put":
        reasons.append("标的下跌对认沽有利，但最终涨幅仍取决于 IV、Gamma 和可成交报价。")

    return {
        "contract_code": position.contract_code,
        "current_price": float(contract["mid"]),
        "entry_price": position.entry_price,
        "quantity": position.quantity,
        "market_value": current_value,
        "pnl": pnl,
        "iv": None if pd.isna(contract["iv"]) else float(contract["iv"]),
        "delta": float(contract["delta"]),
        "gamma": float(contract["gamma"]),
        "vega": float(contract["vega"]),
        "theta": float(contract["theta"]),
        "diagnosis": contract["diagnosis"],
        "reasons": reasons,
    }
