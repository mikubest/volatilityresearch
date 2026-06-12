from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check AkShare market data endpoints.")
    parser.add_argument("--symbol", default="588000")
    parser.add_argument("--dump-sina-underlying", action="store_true", help="Print Sina underlying field/value rows.")
    parser.add_argument("--dump-sina-contract", action="store_true", help="Print the first Sina option contract quote rows.")
    args = parser.parse_args()

    try:
        import akshare as ak  # type: ignore
    except ImportError:
        print("akshare_import: FAIL - AkShare is not installed.")
        return

    checks: list[tuple[str, Callable[[], object]]] = [
        ("eastmoney_etf_spot", lambda: ak.fund_etf_spot_em()),
        ("eastmoney_option_current", lambda: ak.option_current_em()),
        ("sina_underlying_spot", lambda: ak.option_sse_underlying_spot_price_sina(symbol=f"sh{args.symbol}")),
        ("sina_expiry_list", lambda: _first_working_expiry_list(ak, args.symbol)),
        ("sina_option_codes_call", lambda: _first_codes(ak, args.symbol, "看涨期权")),
        ("sina_option_codes_put", lambda: _first_codes(ak, args.symbol, "看跌期权")),
    ]

    for name, fn in checks:
        started = time.perf_counter()
        try:
            result = fn()
            elapsed = time.perf_counter() - started
            rows = len(result) if hasattr(result, "__len__") else "unknown"
            columns = list(getattr(result, "columns", []))[:8]
            print(f"{name}: OK - rows={rows}, seconds={elapsed:.2f}, columns={columns}")
        except Exception as exc:
            elapsed = time.perf_counter() - started
            print(f"{name}: FAIL - seconds={elapsed:.2f}, error={type(exc).__name__}: {exc}")

    if args.dump_sina_underlying:
        try:
            raw = ak.option_sse_underlying_spot_price_sina(symbol=f"sh{args.symbol}")
            print("sina_underlying_spot_dump:")
            print(raw.to_string(index=False))
        except Exception as exc:
            print(f"sina_underlying_spot_dump: FAIL - {type(exc).__name__}: {exc}")

    if args.dump_sina_contract:
        try:
            codes = _first_codes(ak, args.symbol, "看涨期权")
            code_col = "期权代码" if "期权代码" in codes.columns else codes.columns[-1]
            first_code = str(codes[code_col].dropna().iloc[0])
            raw = ak.option_sse_spot_price_sina(symbol=first_code)
            print(f"sina_option_contract_dump: {first_code}")
            print(raw.to_string(index=False))
        except Exception as exc:
            print(f"sina_option_contract_dump: FAIL - {type(exc).__name__}: {exc}")


def _sina_candidates(symbol: str) -> list[str]:
    if symbol == "510050":
        return ["50ETF"]
    if symbol == "510300":
        return ["300ETF"]
    if symbol == "588000":
        return ["科创50ETF", "科创ETF", "588000"]
    return [symbol]


def _first_working_expiry_list(ak: object, symbol: str) -> object:
    errors: list[str] = []
    for candidate in _sina_candidates(symbol):
        try:
            values = ak.option_sse_list_sina(symbol=candidate, exchange="null")
            if values:
                return values
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("; ".join(errors))


def _first_codes(ak: object, symbol: str, option_type: str) -> object:
    expiry_list = _first_working_expiry_list(ak, symbol)
    trade_date = str(expiry_list[0])
    return ak.option_sse_codes_sina(symbol=option_type, trade_date=trade_date, underlying=symbol)


if __name__ == "__main__":
    main()
