from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd


class AkShareUnavailable(RuntimeError):
    pass


def _require_akshare() -> Any:
    try:
        import akshare as ak  # type: ignore
    except ImportError as exc:
        raise AkShareUnavailable("AkShare is not installed. Install requirements.txt or use sample data.") from exc
    return ak


def get_underlying_quote(symbol: str = "588000") -> dict[str, float | str]:
    ak = _require_akshare()
    errors: list[str] = []

    try:
        raw = ak.option_sse_underlying_spot_price_sina(symbol=f"sh{symbol}")
        data = _field_value_frame_to_dict(raw)
        price = _first_number_from_dict(
            data,
            ["最近成交价", "最新价", "现价", "当前价", "价格", "标的证券最新价", "标的最新价", "基金最新价"],
            fuzzy=["最近成交", "最新", "现价", "当前", "标的"],
            value_range=(0.01, 20.0),
        )
        prev_close = _first_number_from_dict(
            data,
            ["昨日收盘价", "昨收价", "昨收", "昨日收盘", "标的证券昨收"],
            fuzzy=["昨收", "昨日收盘"],
            default=0.0,
            value_range=(0.01, 20.0),
        )
        change_pct = _first_number_from_dict(data, ["涨幅", "涨跌幅", "涨跌幅%"], default=0.0) / 100.0
        if change_pct == 0.0 and price > 0 and prev_close > 0:
            change_pct = price / prev_close - 1.0
        if price > 0:
            return {
                "symbol": symbol,
                "name": str(_first_value_from_dict(data, ["证券简称", "名称", "标的证券简称"], default=symbol)),
                "price": price,
                "prev_close": prev_close or price / (1 + change_pct),
                "change_pct": change_pct,
            }
    except Exception as exc:  # pragma: no cover - depends on external API
        errors.append(f"sina_underlying={exc}")

    try:
        spot = ak.fund_etf_spot_em()
        candidates = spot[spot.astype(str).apply(lambda row: row.str.contains(symbol, regex=False).any(), axis=1)]
        if candidates.empty:
            raise AkShareUnavailable(f"Could not find ETF quote for {symbol}.")
        row = candidates.iloc[0]
        price = _first_number(row, ["最新价", "最新", "现价"])
        prev_close = _first_number(row, ["昨收", "昨日收盘"])
        change_pct = _first_number(row, ["涨跌幅", "涨跌幅%"], default=0.0) / 100.0
        return {
            "symbol": symbol,
            "name": str(row.get("名称", symbol)),
            "price": price,
            "prev_close": prev_close or price / (1 + change_pct),
            "change_pct": change_pct,
        }
    except Exception as exc:  # pragma: no cover - depends on external API
        errors.append(f"eastmoney_etf={exc}")

    raise AkShareUnavailable(f"Could not find ETF quote for {symbol}: {'; '.join(errors)}")


def get_option_chain(symbol: str = "588000", as_of: date | None = None) -> pd.DataFrame:
    ak = _require_akshare()
    as_of = as_of or date.today()
    errors: list[str] = []

    try:
        frame = _get_option_chain_sina(ak, symbol=symbol, as_of=as_of)
        if not frame.empty:
            return frame
    except Exception as exc:  # pragma: no cover - depends on external API
        errors.append(f"sina={exc}")

    # Eastmoney is useful when available, but many local proxy setups reject it.
    for loader in [lambda: ak.option_current_em()]:
        try:
            raw = loader()
            frame = _normalize_option_frame(raw, symbol=symbol, as_of=as_of)
            if not frame.empty:
                return frame
        except Exception as exc:  # pragma: no cover - depends on external API
            errors.append(f"eastmoney={exc}")

    raise AkShareUnavailable(f"Could not load option chain for {symbol}: {'; '.join(errors)}")


def _get_option_chain_sina(ak: Any, symbol: str, as_of: date) -> pd.DataFrame:
    trade_dates = _sina_trade_dates(ak, symbol)
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for trade_date in trade_dates:
        expiry = _sina_expiry_date(ak, trade_date=trade_date, symbol=symbol, as_of=as_of)
        for option_type, type_name in (("call", "看涨期权"), ("put", "看跌期权")):
            try:
                codes = ak.option_sse_codes_sina(symbol=type_name, trade_date=trade_date, underlying=symbol)
            except Exception as exc:  # pragma: no cover - depends on external API
                errors.append(f"codes({trade_date},{type_name})={exc}")
                continue
            for code in _extract_option_codes(codes):
                try:
                    spot = ak.option_sse_spot_price_sina(symbol=str(code))
                    row = _normalize_sina_contract(spot, contract_code=str(code), option_type=option_type, expiry=expiry)
                    if row:
                        rows.append(row)
                except Exception as exc:  # pragma: no cover - depends on external API
                    errors.append(f"spot({code})={exc}")
    if rows:
        return pd.DataFrame(rows)
    raise AkShareUnavailable("; ".join(errors) if errors else "No Sina option contracts returned.")


def _sina_trade_dates(ak: Any, symbol: str) -> list[str]:
    candidates = _sina_symbol_candidates(symbol)
    errors: list[str] = []
    for candidate in candidates:
        try:
            values = ak.option_sse_list_sina(symbol=candidate, exchange="null")
            dates = [str(value) for value in values if str(value).isdigit()]
            if dates:
                return dates
        except Exception as exc:  # pragma: no cover - depends on external API
            errors.append(f"{candidate}={exc}")
    raise AkShareUnavailable(f"Could not load Sina expiry months for {symbol}: {'; '.join(errors)}")


def _sina_symbol_candidates(symbol: str) -> list[str]:
    mapping = {
        "510050": ["50ETF"],
        "510300": ["300ETF"],
        "588000": ["科创50ETF", "科创ETF", "588000"],
    }
    return mapping.get(symbol, [symbol])


def _sina_expiry_date(ak: Any, *, trade_date: str, symbol: str, as_of: date) -> str:
    for candidate in _sina_symbol_candidates(symbol):
        try:
            value = ak.option_sse_expire_day_sina(trade_date=trade_date, symbol=candidate, exchange="null")
            if isinstance(value, tuple) and value:
                return _normalize_expiry(value[0], as_of)
        except Exception:
            continue
    return _normalize_expiry(f"{trade_date}01", as_of)


def _extract_option_codes(codes: pd.DataFrame) -> list[str]:
    if codes is None or codes.empty:
        return []
    code_col = "期权代码" if "期权代码" in codes.columns else codes.columns[-1]
    return [str(value).strip() for value in codes[code_col].dropna().tolist() if str(value).strip()]


def _normalize_sina_contract(
    raw: pd.DataFrame,
    *,
    contract_code: str,
    option_type: str,
    expiry: str,
) -> dict[str, object] | None:
    data = _field_value_frame_to_dict(raw)
    strike = _first_number_from_dict(data, ["行权价", "执行价"])
    bid = _first_number_from_dict(data, ["买价", "申买价一"])
    ask = _first_number_from_dict(data, ["卖价", "申卖价一"])
    last = _first_number_from_dict(data, ["最新价", "现价"])
    open_interest = int(_first_number_from_dict(data, ["持仓量"], default=0.0))
    volume = int(_first_number_from_dict(data, ["成交量", "成交"], default=0.0))
    if not contract_code or not strike:
        return None
    return {
        "contract_code": contract_code,
        "option_type": option_type,
        "strike": strike,
        "expiry": expiry,
        "last": last,
        "bid": bid,
        "ask": ask,
        "volume": volume,
        "open_interest": open_interest,
    }


def _normalize_option_frame(raw: pd.DataFrame, symbol: str, as_of: date) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()

    frame = raw.copy()
    frame.columns = [str(col).strip() for col in frame.columns]
    rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        text = " ".join(str(v) for v in row.values)
        if symbol not in text and "科创" not in text:
            continue

        contract_code = str(_first_existing(row, ["合约编码", "期权代码", "代码", "合约代码"], ""))
        option_type = _infer_option_type(row, text)
        strike = _first_number(row, ["行权价", "执行价", "exercise_price", "strike"])
        expiry = _first_existing(row, ["到期日", "expire_date", "maturity_date", "交割月"], "")
        bid = _first_number(row, ["买价", "买一价", "bid", "买入价"], default=0.0)
        ask = _first_number(row, ["卖价", "卖一价", "ask", "卖出价"], default=0.0)
        last = _first_number(row, ["最新价", "现价", "last", "收盘价"], default=0.0)
        volume = int(_first_number(row, ["成交量", "volume"], default=0.0))
        open_interest = int(_first_number(row, ["持仓量", "open_interest"], default=0.0))
        if not contract_code or not option_type or not strike:
            continue
        rows.append(
            {
                "contract_code": contract_code,
                "option_type": option_type,
                "strike": strike,
                "expiry": _normalize_expiry(expiry, as_of),
                "last": last,
                "bid": bid,
                "ask": ask,
                "volume": volume,
                "open_interest": open_interest,
            }
        )

    return pd.DataFrame(rows)


def _first_existing(row: pd.Series, names: list[str], default: object = None) -> object:
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def _first_number(row: pd.Series, names: list[str], default: float = 0.0) -> float:
    value = _first_existing(row, names, default)
    try:
        return float(str(value).replace("%", "").replace(",", ""))
    except (TypeError, ValueError):
        return default


def _field_value_frame_to_dict(raw: pd.DataFrame) -> dict[str, object]:
    if raw is None or raw.empty:
        return {}
    columns = [str(col) for col in raw.columns]
    if "字段" in columns and "值" in columns:
        return {str(row["字段"]).strip(): row["值"] for _, row in raw.iterrows()}
    if len(columns) >= 2:
        return {str(row.iloc[0]).strip(): row.iloc[1] for _, row in raw.iterrows()}
    return {}


def _first_value_from_dict(data: dict[str, object], names: list[str], default: object = None) -> object:
    for name in names:
        if name in data and pd.notna(data[name]):
            return data[name]
    return default


def _first_number_from_dict(
    data: dict[str, object],
    names: list[str],
    default: float = 0.0,
    *,
    fuzzy: list[str] | None = None,
    value_range: tuple[float, float] | None = None,
) -> float:
    for name in names:
        value = _parse_number(data.get(name))
        if _number_ok(value, value_range):
            return value
    for key, raw_value in data.items():
        key_text = str(key)
        if fuzzy and any(token in key_text for token in fuzzy):
            value = _parse_number(raw_value)
            if _number_ok(value, value_range):
                return value
    return default


def _parse_number(value: object) -> float:
    if value is None or pd.isna(value):
        return 0.0
    try:
        return float(str(value).replace("%", "").replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def _number_ok(value: float, value_range: tuple[float, float] | None) -> bool:
    if value == 0.0:
        return False
    if value_range is None:
        return True
    low, high = value_range
    return low <= value <= high


def _infer_option_type(row: pd.Series, text: str) -> str | None:
    direct = str(_first_existing(row, ["认购认沽", "期权类型", "option_type"], "")).lower()
    combined = f"{direct} {text}".lower()
    if "认购" in combined or "购" in combined or "call" in combined:
        return "call"
    if "认沽" in combined or "沽" in combined or "put" in combined:
        return "put"
    return None


def _normalize_expiry(value: object, as_of: date) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return (pd.Timestamp(as_of) + pd.Timedelta(days=30)).date().isoformat()
    return parsed.date().isoformat()
