from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


SCHEMA_VERSION = 1
METRIC_EXTRA_COLUMNS = {
    "iv_status": "TEXT",
}
VOL_EXTRA_COLUMNS = {
    "vol_percentile": "REAL",
    "vol_regime": "TEXT",
    "future_1d_return": "REAL",
    "future_5d_return": "REAL",
    "kmeans_vol_regime": "TEXT",
    "directional_kmeans_regime": "TEXT",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteStore:
    def __init__(self, path: str | Path = "storage/quotes.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingest_runs (
                    run_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    source TEXT NOT NULL,
                    as_of TEXT NOT NULL,
                    note TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS underlying_quotes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT,
                    price REAL NOT NULL,
                    prev_close REAL,
                    change_pct REAL,
                    quote_time TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ingest_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS underlying_daily_prices (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL NOT NULL,
                    volume REAL,
                    amount REAL,
                    PRIMARY KEY (symbol, date)
                );

                CREATE TABLE IF NOT EXISTS volatility_metrics (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    close REAL NOT NULL,
                    return REAL,
                    log_return REAL,
                    hv_5d REAL,
                    hv_10d REAL,
                    hv_20d REAL,
                    hv_60d REAL,
                    ewma_vol REAL,
                    garch11_vol REAL,
                    vol_percentile REAL,
                    vol_regime TEXT,
                    future_1d_return REAL,
                    future_5d_return REAL,
                    kmeans_vol_regime TEXT,
                    directional_kmeans_regime TEXT,
                    PRIMARY KEY (symbol, date)
                );

                CREATE TABLE IF NOT EXISTS option_quotes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    contract_code TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike REAL NOT NULL,
                    expiry TEXT NOT NULL,
                    last REAL,
                    bid REAL,
                    ask REAL,
                    mid REAL,
                    spread REAL,
                    spread_pct REAL,
                    volume INTEGER,
                    open_interest INTEGER,
                    quote_time TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ingest_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS option_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    contract_code TEXT NOT NULL,
                    days_to_expiry INTEGER,
                    T REAL,
                    iv REAL,
                    atm_iv REAL,
                    iv_vs_atm REAL,
                    iv_vs_hv REAL,
                    theoretical_price REAL,
                    delta REAL,
                    gamma REAL,
                    vega REAL,
                    theta REAL,
                    valuation_gap REAL,
                    valuation_gap_pct REAL,
                    quote_quality TEXT,
                    diagnosis TEXT,
                    quote_time TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES ingest_runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_option_quotes_contract_time
                    ON option_quotes(contract_code, quote_time);
                CREATE INDEX IF NOT EXISTS idx_option_metrics_contract_time
                    ON option_metrics(contract_code, quote_time);
                CREATE INDEX IF NOT EXISTS idx_underlying_symbol_time
                    ON underlying_quotes(symbol, quote_time);
                CREATE INDEX IF NOT EXISTS idx_volatility_symbol_date
                    ON volatility_metrics(symbol, date);
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )
            _ensure_columns(conn, "option_metrics", METRIC_EXTRA_COLUMNS)
            _ensure_columns(conn, "volatility_metrics", VOL_EXTRA_COLUMNS)

    def save_snapshot(
        self,
        *,
        run_id: str,
        symbol: str,
        source: str,
        as_of: str,
        note: str,
        underlying: dict[str, float | str],
        enriched_chain: pd.DataFrame,
        quote_time: str | None = None,
    ) -> None:
        quote_time = quote_time or utc_now_iso()
        self.initialize()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO ingest_runs(run_id, symbol, source, as_of, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, symbol, source, as_of, note, quote_time),
            )
            conn.execute(
                """
                INSERT INTO underlying_quotes(run_id, symbol, name, price, prev_close, change_pct, quote_time)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    symbol,
                    str(underlying.get("name", symbol)),
                    float(underlying["price"]),
                    _maybe_float(underlying.get("prev_close")),
                    _maybe_float(underlying.get("change_pct")),
                    quote_time,
                ),
            )
            conn.executemany(
                """
                INSERT INTO option_quotes(
                    run_id, symbol, contract_code, option_type, strike, expiry, last, bid, ask,
                    mid, spread, spread_pct, volume, open_interest, quote_time
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _quote_rows(run_id, symbol, enriched_chain, quote_time),
            )
            conn.executemany(
                """
                INSERT INTO option_metrics(
                    run_id, symbol, contract_code, days_to_expiry, T, iv, iv_status, atm_iv, iv_vs_atm,
                    iv_vs_hv, theoretical_price, delta, gamma, vega, theta, valuation_gap,
                    valuation_gap_pct, quote_quality, diagnosis, quote_time
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _metric_rows(run_id, symbol, enriched_chain, quote_time),
            )

    def latest_option_metrics(self, symbol: str) -> pd.DataFrame:
        self.initialize()
        query = """
            SELECT oq.*, om.iv, om.atm_iv, om.iv_vs_atm, om.iv_vs_hv, om.theoretical_price,
                   om.delta, om.gamma, om.vega, om.theta, om.iv_status, om.quote_quality, om.diagnosis
            FROM option_quotes oq
            JOIN option_metrics om
              ON oq.run_id = om.run_id AND oq.contract_code = om.contract_code
            WHERE oq.symbol = ?
              AND oq.run_id = (SELECT run_id FROM ingest_runs WHERE symbol = ? ORDER BY created_at DESC LIMIT 1)
            ORDER BY oq.expiry, oq.strike, oq.option_type
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(symbol, symbol))

    def data_quality_summary(self, symbol: str) -> dict[str, object]:
        latest = self.latest_option_metrics(symbol)
        if latest.empty:
            return {"symbol": symbol, "contracts": 0, "usable_contracts": 0, "warnings": ["No stored data."]}
        quality_counts = {str(k): int(v) for k, v in latest["quote_quality"].value_counts(dropna=False).to_dict().items()}
        usable = int((latest["quote_quality"] == "可判断").sum())
        warnings: list[str] = []
        if usable < len(latest) * 0.5:
            warnings.append("Less than half of contracts are usable for valuation.")
        wide = latest[latest["spread_pct"].fillna(0) > 0.25]
        if not wide.empty:
            warnings.append(f"{len(wide)} contracts have spread_pct above 25%.")
        missing_iv = latest["iv"].isna().sum()
        if missing_iv:
            warnings.append(f"{int(missing_iv)} contracts have no implied volatility.")
        iv_status_counts = {}
        if "iv_status" in latest.columns:
            iv_status_counts = {str(k): int(v) for k, v in latest["iv_status"].value_counts(dropna=False).to_dict().items()}
        return {
            "symbol": symbol,
            "contracts": int(len(latest)),
            "usable_contracts": usable,
            "quality_counts": quality_counts,
            "iv_status_counts": iv_status_counts,
            "warnings": warnings,
        }

    def save_underlying_history(self, prices: pd.DataFrame, vol_metrics: pd.DataFrame) -> None:
        self.initialize()
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO underlying_daily_prices(
                    symbol, date, open, high, low, close, volume, amount
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _daily_price_rows(prices),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO volatility_metrics(
                    symbol, date, close, return, log_return, hv_5d, hv_10d, hv_20d,
                    hv_60d, ewma_vol, garch11_vol, vol_percentile, vol_regime,
                    future_1d_return, future_5d_return, kmeans_vol_regime, directional_kmeans_regime
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _vol_metric_rows(vol_metrics),
            )

    def latest_volatility_metrics(self, symbol: str) -> dict[str, object]:
        self.initialize()
        query = """
            SELECT * FROM volatility_metrics
            WHERE symbol = ?
            ORDER BY date DESC
            LIMIT 1
        """
        with self.connect() as conn:
            rows = pd.read_sql_query(query, conn, params=(symbol,))
        if rows.empty:
            return {}
        return rows.iloc[0].to_dict()

    def latest_atm_iv_by_expiry(self, symbol: str) -> pd.DataFrame:
        self.initialize()
        query = """
            SELECT oq.expiry, AVG(om.atm_iv) AS atm_iv, COUNT(*) AS contracts
            FROM option_quotes oq
            JOIN option_metrics om
              ON oq.run_id = om.run_id AND oq.contract_code = om.contract_code
            WHERE oq.symbol = ?
              AND oq.run_id = (SELECT run_id FROM ingest_runs WHERE symbol = ? ORDER BY created_at DESC LIMIT 1)
              AND om.atm_iv IS NOT NULL
            GROUP BY oq.expiry
            ORDER BY oq.expiry
        """
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=(symbol, symbol))


def _quote_rows(run_id: str, symbol: str, frame: pd.DataFrame, quote_time: str) -> Iterable[tuple[object, ...]]:
    for _, row in frame.iterrows():
        yield (
            run_id,
            symbol,
            row["contract_code"],
            row["option_type"],
            _maybe_float(row["strike"]),
            str(row["expiry"]),
            _maybe_float(row.get("last")),
            _maybe_float(row.get("bid")),
            _maybe_float(row.get("ask")),
            _maybe_float(row.get("mid")),
            _maybe_float(row.get("spread")),
            _maybe_float(row.get("spread_pct")),
            _maybe_int(row.get("volume")),
            _maybe_int(row.get("open_interest")),
            quote_time,
        )


def _metric_rows(run_id: str, symbol: str, frame: pd.DataFrame, quote_time: str) -> Iterable[tuple[object, ...]]:
    for _, row in frame.iterrows():
        yield (
            run_id,
            symbol,
            row["contract_code"],
            _maybe_int(row.get("days_to_expiry")),
            _maybe_float(row.get("T")),
            _maybe_float(row.get("iv")),
            row.get("iv_status"),
            _maybe_float(row.get("atm_iv")),
            _maybe_float(row.get("iv_vs_atm")),
            _maybe_float(row.get("iv_vs_hv")),
            _maybe_float(row.get("theoretical_price")),
            _maybe_float(row.get("delta")),
            _maybe_float(row.get("gamma")),
            _maybe_float(row.get("vega")),
            _maybe_float(row.get("theta")),
            _maybe_float(row.get("valuation_gap")),
            _maybe_float(row.get("valuation_gap_pct")),
            row.get("quote_quality"),
            row.get("diagnosis"),
            quote_time,
        )


def _daily_price_rows(frame: pd.DataFrame) -> Iterable[tuple[object, ...]]:
    for _, row in frame.iterrows():
        yield (
            row["symbol"],
            pd.to_datetime(row["date"]).date().isoformat(),
            _maybe_float(row.get("open")),
            _maybe_float(row.get("high")),
            _maybe_float(row.get("low")),
            _maybe_float(row.get("close")),
            _maybe_float(row.get("volume")),
            _maybe_float(row.get("amount")),
        )


def _vol_metric_rows(frame: pd.DataFrame) -> Iterable[tuple[object, ...]]:
    for _, row in frame.iterrows():
        yield (
            row["symbol"],
            pd.to_datetime(row["date"]).date().isoformat(),
            _maybe_float(row.get("close")),
            _maybe_float(row.get("return")),
            _maybe_float(row.get("log_return")),
            _maybe_float(row.get("hv_5d")),
            _maybe_float(row.get("hv_10d")),
            _maybe_float(row.get("hv_20d")),
            _maybe_float(row.get("hv_60d")),
            _maybe_float(row.get("ewma_vol")),
            _maybe_float(row.get("garch11_vol")),
            _maybe_float(row.get("vol_percentile")),
            row.get("vol_regime"),
            _maybe_float(row.get("future_1d_return")),
            _maybe_float(row.get("future_5d_return")),
            row.get("kmeans_vol_regime"),
            row.get("directional_kmeans_regime"),
        )


def _maybe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _maybe_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, column_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {column_type}")
