from __future__ import annotations

from model.bs import bsm_price, intrinsic_value


def implied_volatility_status(
    option_type: str,
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    *,
    lower: float = 0.0001,
    upper: float = 5.0,
    tol: float = 1e-6,
) -> str:
    if market_price <= 0:
        return "non_positive_market_price"
    if T <= 0:
        return "expired_or_zero_time"
    intrinsic = intrinsic_value(option_type, S, K)
    if market_price < intrinsic - 1e-8:
        return "below_intrinsic_value"
    low_price = bsm_price(option_type, S, K, T, r, q, lower)
    high_price = bsm_price(option_type, S, K, T, r, q, upper)
    if market_price < low_price - tol:
        return "below_min_model_price"
    if market_price > high_price + tol:
        return "above_max_model_price"
    return "ok"


def implied_volatility(
    option_type: str,
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    *,
    lower: float = 0.0001,
    upper: float = 5.0,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float | None:
    status = implied_volatility_status(option_type, market_price, S, K, T, r, q, lower=lower, upper=upper, tol=tol)
    if status != "ok":
        return None

    lo, hi = lower, upper
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        price = bsm_price(option_type, S, K, T, r, q, mid)
        diff = price - market_price
        if abs(diff) < tol:
            return mid
        if diff > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0
