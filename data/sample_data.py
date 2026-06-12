from __future__ import annotations

from datetime import date

import pandas as pd


def get_sample_underlying() -> dict[str, float | str]:
    return {
        "symbol": "588000",
        "name": "科创50ETF",
        "price": 0.882,
        "prev_close": 0.900,
        "change_pct": -0.02,
    }


def get_sample_option_chain(as_of: date | None = None) -> pd.DataFrame:
    as_of = as_of or date.today()
    expiries = [
        pd.Timestamp(as_of) + pd.Timedelta(days=25),
        pd.Timestamp(as_of) + pd.Timedelta(days=60),
        pd.Timestamp(as_of) + pd.Timedelta(days=120),
    ]
    strikes = [0.80, 0.85, 0.90, 0.95, 1.00]
    rows: list[dict[str, object]] = []

    for expiry in expiries:
        days = max((expiry.date() - as_of).days, 1)
        term_factor = (days / 365) ** 0.5
        for strike in strikes:
            moneyness = strike / 0.882
            skew = 0.04 * (moneyness - 1.0)
            base_iv = 0.30 + skew + (0.02 if days > 90 else 0.0)
            for option_type in ("call", "put"):
                intrinsic = max(0.882 - strike, 0.0) if option_type == "call" else max(strike - 0.882, 0.0)
                time_value = max(0.006, 0.882 * base_iv * term_factor * 0.18)
                mid = intrinsic + time_value
                if option_type == "put" and strike == 0.90 and days < 40:
                    mid *= 0.92
                spread = max(0.002, mid * (0.04 + abs(moneyness - 1.0) * 0.1))
                volume = int(max(3, 900 - abs(strike - 0.90) * 3200 - days * 2))
                rows.append(
                    {
                        "contract_code": f"MOCK-{option_type[0].upper()}-{expiry:%Y%m}-{strike:.3f}",
                        "option_type": option_type,
                        "strike": strike,
                        "expiry": expiry.date().isoformat(),
                        "last": round(mid * (1.0 + (0.01 if option_type == "call" else -0.005)), 4),
                        "bid": round(max(mid - spread / 2, 0.0001), 4),
                        "ask": round(mid + spread / 2, 4),
                        "volume": volume,
                        "open_interest": int(volume * 8 + 1000),
                    }
                )

    return pd.DataFrame(rows)
