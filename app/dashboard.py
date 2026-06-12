from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from data.sample_data import get_sample_option_chain, get_sample_underlying
from model.scenario import Position, diagnose_position, scenario_matrix
from model.surface import enrich_option_chain, pivot_surface

try:
    import plotly.express as px
    import streamlit as st
except ImportError as exc:  # pragma: no cover - interactive dependency
    raise SystemExit("Please install Streamlit and Plotly: pip install -r requirements.txt") from exc


def main() -> None:
    st.set_page_config(page_title="588000 期权研究", layout="wide")
    st.title("588000 科创50ETF期权研究")
    st.caption("研究辅助工具，不构成交易建议。")

    with st.sidebar:
        source = st.radio("数据源", ["sample", "akshare"], horizontal=True)
        risk_free_rate = st.number_input("无风险利率", min_value=0.0, max_value=0.1, value=0.018, step=0.001)
        dividend_yield = st.number_input("分红/持有成本 q", min_value=-0.05, max_value=0.1, value=0.0, step=0.001)
        historical_vol = st.number_input("标的历史波动率", min_value=0.01, max_value=2.0, value=0.28, step=0.01)
        max_spread_pct = st.slider("最大可接受买卖价差占比", 0.02, 0.8, 0.25, 0.01)
        min_volume = st.number_input("最低成交量", min_value=0, value=10, step=5)

    underlying, chain, source_note = load_data(source)
    enriched = enrich_option_chain(
        chain,
        underlying_price=float(underlying["price"]),
        as_of=date.today(),
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        historical_volatility=historical_vol,
        max_spread_pct=max_spread_pct,
        min_volume=int(min_volume),
    )

    cols = st.columns(4)
    cols[0].metric("标的", f"{underlying['symbol']} {underlying['name']}")
    cols[1].metric("当前价格", f"{float(underlying['price']):.3f}")
    cols[2].metric("今日涨跌", f"{float(underlying['change_pct']) * 100:.2f}%")
    cols[3].metric("合约数", len(enriched))
    st.info(source_note)

    show_position_panel(enriched, float(underlying["price"]))
    show_chain(enriched)
    show_charts(enriched)


def load_data(source: str) -> tuple[dict[str, object], pd.DataFrame, str]:
    if source == "akshare":
        try:
            from data.akshare_client import get_option_chain, get_underlying_quote

            return get_underlying_quote("588000"), get_option_chain("588000"), "当前使用 AkShare 数据。若字段异常，请切回样例数据并检查接口。"
        except Exception as exc:
            return get_sample_underlying(), get_sample_option_chain(), f"AkShare 数据不可用，已退回样例数据：{exc}"
    return get_sample_underlying(), get_sample_option_chain(), "当前使用内置样例数据，用于验证完整流程。"


def show_position_panel(enriched: pd.DataFrame, underlying_price: float) -> None:
    st.subheader("持仓诊断")
    default_contract = "MOCK-P-202607-0.900"
    contract_code = st.selectbox(
        "合约代码",
        enriched["contract_code"].tolist(),
        index=max(enriched["contract_code"].tolist().index(default_contract), 0) if default_contract in enriched["contract_code"].tolist() else 0,
    )
    entry_price = st.number_input("买入价格", min_value=0.0, value=0.035, step=0.001, format="%.4f")
    quantity = st.number_input("持仓数量", min_value=1, value=10000, step=100)
    contract = enriched.loc[enriched["contract_code"] == contract_code].iloc[0]
    position = Position(contract_code=contract_code, entry_price=float(entry_price), quantity=int(quantity), side="long")
    diag = diagnose_position(contract, position, underlying_change_pct=-0.02)

    cols = st.columns(6)
    cols[0].metric("当前中间价", f"{diag['current_price']:.4f}")
    cols[1].metric("盈亏", f"{diag['pnl']:.2f}")
    cols[2].metric("IV", "N/A" if diag["iv"] is None else f"{diag['iv'] * 100:.2f}%")
    cols[3].metric("Delta", f"{diag['delta']:.3f}")
    cols[4].metric("Vega/vol", f"{diag['vega']:.4f}")
    cols[5].metric("Theta/day", f"{diag['theta']:.4f}")
    st.write(f"诊断：**{diag['diagnosis']}**")
    for reason in diag["reasons"]:
        st.write(f"- {reason}")

    scenarios = scenario_matrix(contract, underlying_price=underlying_price, position=position)
    today = scenarios[scenarios["time_label"] == "今天"]
    heat = today.pivot_table(index="iv_shift", columns="underlying_move", values="pnl")
    fig = px.imshow(
        heat,
        labels={"x": "标的变化", "y": "IV 变化", "color": "预估盈亏"},
        aspect="auto",
        color_continuous_scale="RdYlGn",
    )
    st.plotly_chart(fig, use_container_width=True)


def show_chain(enriched: pd.DataFrame) -> None:
    st.subheader("期权链")
    display_cols = [
        "contract_code",
        "option_type",
        "strike",
        "expiry",
        "last",
        "bid",
        "ask",
        "mid",
        "spread_pct",
        "volume",
        "iv",
        "delta",
        "gamma",
        "vega",
        "theta",
        "diagnosis",
        "quote_quality",
    ]
    st.dataframe(enriched[display_cols], use_container_width=True)


def show_charts(enriched: pd.DataFrame) -> None:
    st.subheader("曲面与期限结构")
    left, right = st.columns(2)
    with left:
        iv_surface = pivot_surface(enriched, "iv", option_type="put")
        st.plotly_chart(px.imshow(iv_surface, labels={"x": "到期日", "y": "执行价", "color": "Put IV"}, aspect="auto"), use_container_width=True)
    with right:
        price_surface = pivot_surface(enriched, "theoretical_price", option_type="put")
        st.plotly_chart(px.imshow(price_surface, labels={"x": "到期日", "y": "执行价", "color": "理论价"}, aspect="auto"), use_container_width=True)

    valid = enriched[enriched["iv"].notna()]
    if not valid.empty:
        st.plotly_chart(
            px.line(valid, x="strike", y="iv", color="expiry", line_dash="option_type", markers=True, title="Volatility Skew / Smile"),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
