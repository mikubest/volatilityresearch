from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.sqlite_store import SQLiteStore
from model.volatility import volatility_state_summary, welch_t_test_by_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare realized volatility with latest option ATM IV.")
    parser.add_argument("--symbol", default="588000")
    parser.add_argument("--db", default=str(ROOT / "storage" / "quotes.sqlite"))
    args = parser.parse_args()

    store = SQLiteStore(args.db)
    vol = store.latest_volatility_metrics(args.symbol)
    atm = store.latest_atm_iv_by_expiry(args.symbol)
    if not vol:
        print("No realized volatility data. Run jobs/ingest_underlying_history.py first.")
        return

    print(f"Symbol: {args.symbol}")
    print(f"Vol date: {vol['date']}")
    print(f"Close: {float(vol['close']):.4f}")
    print(f"HV 5d: {_pct(vol.get('hv_5d'))}")
    print(f"HV 20d: {_pct(vol.get('hv_20d'))}")
    print(f"HV 60d: {_pct(vol.get('hv_60d'))}")
    print(f"EWMA vol: {_pct(vol.get('ewma_vol'))}")
    print(f"GARCH(1,1) vol: {_pct(vol.get('garch11_vol'))}")
    print(f"Quantile regime: {vol.get('vol_regime') or 'N/A'}")
    print(f"KMeans regime: {vol.get('kmeans_vol_regime') or 'N/A'}")
    print(f"Directional KMeans regime: {vol.get('directional_kmeans_regime') or 'N/A'}")

    history = _load_vol_history()
    if not history.empty:
        for label, forward_col in [("1d", "future_1d_return"), ("5d", "future_5d_return")]:
            _print_forward_analysis(history, label=label, forward_col=forward_col)

    if atm.empty:
        print("No latest ATM IV data. Run jobs/ingest_market_data.py first.")
        return

    base = _safe_float(vol.get("garch11_vol")) or _safe_float(vol.get("ewma_vol")) or _safe_float(vol.get("hv_20d"))
    print("ATM IV by expiry:")
    for _, row in atm.iterrows():
        iv = _safe_float(row["atm_iv"])
        spread = None if base is None or iv is None else iv - base
        print(f"  {row['expiry']}: ATM IV={_pct(iv)}, IV - model vol={_pct(spread)}, contracts={int(row['contracts'])}")


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _pct(value: object) -> str:
    value = _safe_float(value)
    return "N/A" if value is None else f"{value * 100:.2f}%"


def _load_vol_history() -> pd.DataFrame:
    path = ROOT / "storage" / "underlying_volatility.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _print_forward_analysis(history: pd.DataFrame, *, label: str, forward_col: str) -> None:
    print(f"Forward {label} return analysis:")
    _print_state_summary(history, state_col="kmeans_vol_regime", title="  KMeans regimes", label=label, forward_col=forward_col)
    _print_state_summary(
        history,
        state_col="directional_kmeans_regime",
        title="  Directional KMeans regimes",
        label=label,
        forward_col=forward_col,
    )
    _print_test(
        welch_t_test_by_state(
            history,
            state_col="kmeans_vol_regime",
            left_state="high_vol",
            right_state="low_vol",
            forward_return_col=forward_col,
        ),
        title=f"  Welch test: high_vol vs low_vol future {label} return",
    )
    _print_test(
        welch_t_test_by_state(
            history,
            state_col="directional_kmeans_regime",
            left_state="up_high_vol",
            right_state="up_low_vol",
            forward_return_col=forward_col,
        ),
        title=f"  Welch test: up_high_vol vs up_low_vol future {label} return",
    )
    _print_test(
        welch_t_test_by_state(
            history,
            state_col="directional_kmeans_regime",
            left_state="down_high_vol",
            right_state="down_low_vol",
            forward_return_col=forward_col,
        ),
        title=f"  Welch test: down_high_vol vs down_low_vol future {label} return",
    )


def _print_state_summary(history: pd.DataFrame, *, state_col: str, title: str, label: str, forward_col: str) -> None:
    summary = volatility_state_summary(history, state_col=state_col, forward_return_col=forward_col)
    if summary.empty:
        print(f"{title}: no data")
        return
    print(f"{title}:")
    for _, row in summary.iterrows():
        print(
            "  "
            f"{row['state']}: n={int(row['count'])}, "
            f"E[{label}]={_pct(row['expected_5d_return'])}, "
            f"median={_pct(row['median_5d_return'])}, "
            f"positive_rate={_pct(row['positive_rate'])}"
        )


def _print_test(result: dict[str, object], *, title: str) -> None:
    error = result.get("error")
    if error:
        print(f"{title}: {error}")
        return
    print(
        f"{title}: diff={_pct(result.get('mean_diff'))}, "
        f"t={float(result['t_stat']):.3f}, "
        f"p~={float(result['p_value_approx']):.3f}, "
        f"n={result['left_count']}/{result['right_count']}"
    )


if __name__ == "__main__":
    main()
