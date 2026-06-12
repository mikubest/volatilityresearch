from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt


SQRT_2 = sqrt(2.0)
SQRT_2PI = sqrt(2.0 * pi)


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float


@dataclass(frozen=True)
class PricingResult:
    price: float
    greeks: Greeks


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / SQRT_2))


def norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / SQRT_2PI


def d1_d2(S: float, K: float, T: float, r: float, q: float, sigma: float) -> tuple[float, float]:
    _validate_inputs(S, K, T, sigma)
    sigma_sqrt_t = sigma * sqrt(T)
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigma_sqrt_t
    return d1, d1 - sigma_sqrt_t


def bsm_price(option_type: str, S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return intrinsic_value(option_type, S, K)
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)
    if option_type == "call":
        return S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
    if option_type == "put":
        return K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)
    raise ValueError("option_type must be 'call' or 'put'")


def bsm_greeks(option_type: str, S: float, K: float, T: float, r: float, q: float, sigma: float) -> Greeks:
    if T <= 0 or sigma <= 0:
        return Greeks(delta=0.0, gamma=0.0, vega=0.0, theta=0.0)
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    disc_q = exp(-q * T)
    disc_r = exp(-r * T)
    gamma = disc_q * norm_pdf(d1) / (S * sigma * sqrt(T))
    vega = S * disc_q * norm_pdf(d1) * sqrt(T) / 100.0
    common_theta = -(S * disc_q * norm_pdf(d1) * sigma) / (2.0 * sqrt(T))

    if option_type == "call":
        delta = disc_q * norm_cdf(d1)
        theta = common_theta - r * K * disc_r * norm_cdf(d2) + q * S * disc_q * norm_cdf(d1)
    elif option_type == "put":
        delta = disc_q * (norm_cdf(d1) - 1.0)
        theta = common_theta + r * K * disc_r * norm_cdf(-d2) - q * S * disc_q * norm_cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta / 365.0)


def price_with_greeks(option_type: str, S: float, K: float, T: float, r: float, q: float, sigma: float) -> PricingResult:
    return PricingResult(
        price=bsm_price(option_type, S, K, T, r, q, sigma),
        greeks=bsm_greeks(option_type, S, K, T, r, q, sigma),
    )


def intrinsic_value(option_type: str, S: float, K: float) -> float:
    if option_type == "call":
        return max(S - K, 0.0)
    if option_type == "put":
        return max(K - S, 0.0)
    raise ValueError("option_type must be 'call' or 'put'")


def _validate_inputs(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
