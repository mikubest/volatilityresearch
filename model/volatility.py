from __future__ import annotations

import math

import pandas as pd


TRADING_DAYS = 252


def add_realized_volatility(
    prices: pd.DataFrame,
    *,
    windows: tuple[int, ...] = (5, 10, 20, 60),
    ewma_lambda: float = 0.94,
) -> pd.DataFrame:
    frame = prices.copy().sort_values("date")
    frame["return"] = frame["close"].astype(float).pct_change()
    frame["log_return"] = (frame["close"].astype(float) / frame["close"].astype(float).shift(1)).apply(
        lambda x: math.log(x) if pd.notna(x) and x > 0 else None
    )
    for window in windows:
        frame[f"hv_{window}d"] = frame["log_return"].rolling(window).std() * math.sqrt(TRADING_DAYS)
    frame["ewma_vol"] = ewma_volatility(frame["log_return"], lam=ewma_lambda)
    frame["garch11_vol"] = garch11_forecast_vol(frame["log_return"])
    frame["future_1d_return"] = frame["close"].astype(float).shift(-1) / frame["close"].astype(float) - 1.0
    frame["future_5d_return"] = frame["close"].astype(float).shift(-5) / frame["close"].astype(float) - 1.0
    frame = add_volatility_regime(frame)
    frame = add_kmeans_volatility_regimes(frame)
    return frame


def add_volatility_regime(
    vol_frame: pd.DataFrame,
    *,
    vol_col: str = "garch11_vol",
    low_quantile: float = 0.30,
    high_quantile: float = 0.70,
) -> pd.DataFrame:
    frame = vol_frame.copy()
    valid = frame[vol_col].dropna().astype(float)
    if valid.empty:
        frame["vol_percentile"] = None
        frame["vol_regime"] = "unknown"
        return frame

    low_cutoff = float(valid.quantile(low_quantile))
    high_cutoff = float(valid.quantile(high_quantile))
    frame["vol_percentile"] = frame[vol_col].apply(lambda value: _percentile_rank(valid, value))
    frame["vol_regime"] = frame[vol_col].apply(lambda value: _regime_label(value, low_cutoff, high_cutoff))
    return frame


def ewma_volatility(returns: pd.Series, *, lam: float = 0.94) -> pd.Series:
    variance = []
    prev_var: float | None = None
    for value in returns:
        if pd.isna(value):
            variance.append(None)
            continue
        ret_sq = float(value) ** 2
        prev_var = ret_sq if prev_var is None else lam * prev_var + (1.0 - lam) * ret_sq
        variance.append(prev_var * TRADING_DAYS)
    return pd.Series(variance, index=returns.index).apply(lambda x: math.sqrt(x) if pd.notna(x) else None)


def garch11_forecast_vol(
    returns: pd.Series,
    *,
    alpha: float = 0.08,
    beta: float = 0.90,
) -> pd.Series:
    """Lightweight GARCH(1,1) variance recursion for one-step annualized volatility.

    This is intentionally dependency-free. It uses common alpha/beta defaults and sets
    omega from the sample variance so the long-run variance matches recent realized variance.
    A later phase can replace this with an `arch` maximum-likelihood fit.
    """

    clean = returns.dropna().astype(float)
    if clean.empty:
        return pd.Series([None] * len(returns), index=returns.index)

    long_var = float(clean.var())
    omega = max(long_var * (1.0 - alpha - beta), 1e-12)
    current_var = long_var
    out: list[float | None] = []
    for value in returns:
        if pd.isna(value):
            out.append(None)
            continue
        current_var = omega + alpha * float(value) ** 2 + beta * current_var
        out.append(math.sqrt(current_var * TRADING_DAYS))
    return pd.Series(out, index=returns.index)


def latest_vol_summary(vol_frame: pd.DataFrame) -> dict[str, float | str | None]:
    if vol_frame.empty:
        return {}
    if "vol_regime" not in vol_frame.columns or "vol_percentile" not in vol_frame.columns:
        vol_frame = add_volatility_regime(vol_frame)
    row = vol_frame.dropna(subset=["close"]).iloc[-1]
    keys = [
        "symbol",
        "date",
        "close",
        "return",
        "hv_5d",
        "hv_10d",
        "hv_20d",
        "hv_60d",
        "ewma_vol",
        "garch11_vol",
        "vol_percentile",
        "vol_regime",
        "future_1d_return",
        "future_5d_return",
        "kmeans_vol_regime",
        "directional_kmeans_regime",
    ]
    summary: dict[str, float | str | None] = {}
    for key in keys:
        value = row.get(key)
        if key == "date" and pd.notna(value):
            summary[key] = pd.to_datetime(value).date().isoformat()
        elif pd.isna(value):
            summary[key] = None
        elif key in {"symbol", "vol_regime", "kmeans_vol_regime", "directional_kmeans_regime"}:
            summary[key] = str(value)
        else:
            summary[key] = float(value)
    return summary


def add_kmeans_volatility_regimes(
    vol_frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = ("hv_20d", "ewma_vol", "garch11_vol"),
) -> pd.DataFrame:
    frame = vol_frame.copy()
    frame["kmeans_vol_regime"] = "unknown"
    frame["directional_kmeans_regime"] = "unknown"

    valid_cols = [col for col in feature_cols if col in frame.columns]
    if not valid_cols:
        return frame

    frame = _assign_kmeans_regime(
        frame,
        feature_cols=valid_cols,
        output_col="kmeans_vol_regime",
        label_prefix="",
        cluster_count=3,
    )

    if "return" not in frame.columns:
        return frame

    up_mask = frame["return"].astype(float) >= 0
    down_mask = frame["return"].astype(float) < 0
    frame = _assign_directional_regime(frame, up_mask, valid_cols, direction="up")
    frame = _assign_directional_regime(frame, down_mask, valid_cols, direction="down")
    return frame


def volatility_state_summary(
    vol_frame: pd.DataFrame,
    *,
    state_col: str,
    forward_return_col: str = "future_5d_return",
) -> pd.DataFrame:
    if state_col not in vol_frame.columns or forward_return_col not in vol_frame.columns:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    data = vol_frame.dropna(subset=[forward_return_col])
    data = data[data[state_col].notna() & (data[state_col] != "unknown")]
    for state, group in data.groupby(state_col):
        returns = group[forward_return_col].astype(float)
        rows.append(
            {
                "state": state,
                "count": int(len(returns)),
                "expected_5d_return": float(returns.mean()),
                "median_5d_return": float(returns.median()),
                "positive_rate": float((returns > 0).mean()),
                "std_5d_return": float(returns.std(ddof=1)) if len(returns) > 1 else None,
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["state"]).reset_index(drop=True)


def welch_t_test_by_state(
    vol_frame: pd.DataFrame,
    *,
    state_col: str,
    left_state: str,
    right_state: str,
    forward_return_col: str = "future_5d_return",
) -> dict[str, float | int | str | None]:
    if state_col not in vol_frame.columns or forward_return_col not in vol_frame.columns:
        return {"state_col": state_col, "left_state": left_state, "right_state": right_state, "error": "missing_columns"}

    left = vol_frame.loc[vol_frame[state_col] == left_state, forward_return_col].dropna().astype(float)
    right = vol_frame.loc[vol_frame[state_col] == right_state, forward_return_col].dropna().astype(float)
    result: dict[str, float | int | str | None] = {
        "state_col": state_col,
        "left_state": left_state,
        "right_state": right_state,
        "left_count": int(len(left)),
        "right_count": int(len(right)),
    }
    if len(left) < 2 or len(right) < 2:
        result["error"] = "not_enough_samples"
        return result

    left_mean = float(left.mean())
    right_mean = float(right.mean())
    left_var = float(left.var(ddof=1))
    right_var = float(right.var(ddof=1))
    se_sq = left_var / len(left) + right_var / len(right)
    if se_sq <= 0:
        result["error"] = "zero_standard_error"
        return result

    t_stat = (left_mean - right_mean) / math.sqrt(se_sq)
    numerator = se_sq * se_sq
    denominator = (left_var / len(left)) ** 2 / (len(left) - 1) + (right_var / len(right)) ** 2 / (len(right) - 1)
    df = numerator / denominator if denominator > 0 else None
    result.update(
        {
            "left_mean": left_mean,
            "right_mean": right_mean,
            "mean_diff": left_mean - right_mean,
            "t_stat": float(t_stat),
            "df": None if df is None else float(df),
            # Normal approximation is adequate for a screening report. Use scipy later for exact t CDF.
            "p_value_approx": float(2.0 * (1.0 - _norm_cdf(abs(t_stat)))),
        }
    )
    return result


def _assign_directional_regime(frame: pd.DataFrame, mask: pd.Series, feature_cols: list[str], *, direction: str) -> pd.DataFrame:
    subset = frame.loc[mask].copy()
    if subset.empty:
        return frame
    subset = _assign_kmeans_regime(
        subset,
        feature_cols=feature_cols,
        output_col="directional_kmeans_regime",
        label_prefix=f"{direction}_",
        cluster_count=2,
    )
    frame.loc[subset.index, "directional_kmeans_regime"] = subset["directional_kmeans_regime"]
    return frame


def _assign_kmeans_regime(
    frame: pd.DataFrame,
    *,
    feature_cols: list[str],
    output_col: str,
    label_prefix: str,
    cluster_count: int,
) -> pd.DataFrame:
    data = frame[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid = data.dropna()
    if len(valid) < cluster_count:
        return frame

    labels = _kmeans_labels(valid, cluster_count=cluster_count)
    centers = []
    for cluster_id in range(cluster_count):
        members = valid.iloc[[i for i, label in enumerate(labels) if label == cluster_id]]
        centers.append(float(members["garch11_vol"].mean() if "garch11_vol" in members.columns else members.mean(axis=1).mean()))

    ordered = sorted(range(cluster_count), key=lambda idx: centers[idx])
    if cluster_count == 2:
        names = {ordered[0]: f"{label_prefix}low_vol", ordered[1]: f"{label_prefix}high_vol"}
    else:
        names = {
            ordered[0]: f"{label_prefix}low_vol",
            ordered[1]: f"{label_prefix}neutral_vol",
            ordered[2]: f"{label_prefix}high_vol",
        }

    for idx, label in zip(valid.index, labels):
        frame.loc[idx, output_col] = names[label]
    return frame


def _kmeans_labels(data: pd.DataFrame, *, cluster_count: int, max_iter: int = 100) -> list[int]:
    values = _standardize(data)
    if len(values) < cluster_count:
        return []

    score = data["garch11_vol"] if "garch11_vol" in data.columns else data.mean(axis=1)
    initial_indexes = [score.sort_values().index[int(round(i * (len(score) - 1) / (cluster_count - 1)))] for i in range(cluster_count)]
    centers = [values[data.index.get_loc(idx)].copy() for idx in initial_indexes]
    labels = [0] * len(values)

    for _ in range(max_iter):
        next_labels = [_nearest_center(row, centers) for row in values]
        if next_labels == labels:
            break
        labels = next_labels
        for cluster_id in range(cluster_count):
            members = [values[i] for i, label in enumerate(labels) if label == cluster_id]
            if members:
                centers[cluster_id] = [sum(col) / len(members) for col in zip(*members)]
    return labels


def _standardize(data: pd.DataFrame) -> list[list[float]]:
    out = data.astype(float).copy()
    for col in out.columns:
        std = float(out[col].std(ddof=0))
        mean = float(out[col].mean())
        out[col] = 0.0 if std == 0 else (out[col] - mean) / std
    return out.values.tolist()


def _nearest_center(row: list[float], centers: list[list[float]]) -> int:
    distances = [sum((value - center[i]) ** 2 for i, value in enumerate(row)) for center in centers]
    return int(min(range(len(distances)), key=lambda idx: distances[idx]))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _percentile_rank(valid: pd.Series, value: object) -> float | None:
    if pd.isna(value):
        return None
    return float((valid <= float(value)).mean())


def _regime_label(value: object, low_cutoff: float, high_cutoff: float) -> str:
    if pd.isna(value):
        return "unknown"
    value = float(value)
    if value <= low_cutoff:
        return "low_vol"
    if value >= high_cutoff:
        return "high_vol"
    return "neutral_vol"
