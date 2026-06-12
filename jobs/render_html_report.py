from __future__ import annotations

import json
import math
import sys
from datetime import date
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from data.sample_data import get_sample_option_chain, get_sample_underlying
from model.bs import price_with_greeks
from model.scenario import Position, diagnose_position, scenario_matrix
from model.surface import enrich_option_chain
from model.volatility import (
    add_kmeans_volatility_regimes,
    add_volatility_regime,
    latest_vol_summary,
    volatility_state_summary,
    welch_t_test_by_state,
)
from storage.sqlite_store import SQLiteStore


def main() -> None:
    storage_dir = ROOT / "storage"
    storage_dir.mkdir(exist_ok=True)
    underlying, enriched, source_note = load_report_data()
    contract = _default_contract(enriched, float(underlying["price"]))
    position = Position(contract_code=str(contract["contract_code"]), entry_price=float(contract["mid"]), quantity=10000)
    diagnosis = diagnose_position(contract, position, underlying_change_pct=float(underlying.get("change_pct", 0.0)))
    scenarios = scenario_matrix(contract, underlying_price=float(underlying["price"]), position=position)
    today = scenarios[scenarios["time_label"] == "今天"]
    heat = today.pivot_table(index="iv_shift", columns="underlying_move", values="pnl")

    output = storage_dir / "latest_report.html"
    output.write_text(build_html(underlying, enriched, diagnosis, heat, source_note), encoding="utf-8")
    print(f"Wrote {output}")


def load_report_data() -> tuple[dict[str, object], pd.DataFrame, str]:
    csv_path = ROOT / "storage" / "latest_analysis.csv"
    db_path = ROOT / "storage" / "quotes.sqlite"
    if csv_path.exists():
        enriched = pd.read_csv(csv_path)
        enriched["expiry"] = pd.to_datetime(enriched["expiry"]).dt.date
        underlying = _latest_underlying_from_db(db_path) or get_sample_underlying()
        return underlying, enriched, f"使用最新真实快照：{csv_path}"

    underlying = get_sample_underlying()
    enriched = enrich_option_chain(get_sample_option_chain(), underlying_price=float(underlying["price"]), as_of=date.today())
    return underlying, enriched, "未找到 latest_analysis.csv，使用内置样例数据。"


def _latest_underlying_from_db(db_path: Path) -> dict[str, object] | None:
    if not db_path.exists():
        return None
    try:
        with SQLiteStore(db_path).connect() as conn:
            row = conn.execute(
                """
                SELECT symbol, name, price, prev_close, change_pct
                FROM underlying_quotes
                ORDER BY quote_time DESC
                LIMIT 1
                """
            ).fetchone()
        if not row:
            return None
        return {"symbol": row[0], "name": row[1], "price": row[2], "prev_close": row[3], "change_pct": row[4] or 0.0}
    except Exception:
        return None


def _default_contract(enriched: pd.DataFrame, underlying_price: float) -> pd.Series:
    frame = enriched.copy()
    valid = frame[(frame["option_type"] == "call") & (frame["iv"].notna()) & (frame["quote_quality"] == "可判断")]
    if valid.empty:
        valid = frame[(frame["option_type"] == "call") & (frame["iv"].notna())]
    if valid.empty:
        valid = frame[frame["iv"].notna()]
    if valid.empty:
        valid = frame
    idx = (valid["strike"].astype(float) - underlying_price).abs().idxmin()
    return valid.loc[idx]


def build_html(
    underlying: dict[str, object],
    enriched: pd.DataFrame,
    diagnosis: dict[str, object],
    heat: pd.DataFrame,
    source_note: str,
) -> str:
    display = _display_table(enriched)
    heat_display = _heat_table(heat)
    contracts = _contract_payload(enriched, float(underlying["price"]))
    default_contract_code = str(_default_contract(enriched, float(underlying["price"]))["contract_code"])
    stats = _quality_stats(enriched)
    expiry_payload = _expiry_payload(enriched)
    quality_payload = _quality_payload(stats)
    vol_frame = _load_volatility_frame()
    vol_summary = latest_vol_summary(vol_frame) if not vol_frame.empty else {}
    vol_series_payload = _vol_series_payload(vol_frame)
    regime_payload = _regime_payload(vol_frame)
    vol_cluster_html = _vol_cluster_interpretation(vol_frame, vol_summary)
    reasons = "".join(f"<li>{escape(str(reason))}</li>" for reason in diagnosis["reasons"])

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>588000 期权研究工作台</title>
  <style>
    :root {{
      --bg: #05070b; --panel: #0b1118; --panel-2: #07131a; --ink: #e6fbff; --muted: #7fa6ad;
      --line: rgba(57,197,187,.28); --accent: #39c5bb; --accent-2: #66f6ff; --soft: rgba(57,197,187,.10); --nav: #030509;
      --good: #38e6a7; --warn: #f6c453; --bad: #ff5c7c; --grid: rgba(126,245,255,.14);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background: radial-gradient(circle at 20% -10%, rgba(57,197,187,.18), transparent 34%), linear-gradient(180deg, #061018 0%, var(--bg) 42%);
      color: var(--ink); font-family: Arial, "Microsoft YaHei", sans-serif;
    }}
    header {{ background: linear-gradient(135deg, rgba(3,5,9,.98), rgba(5,24,31,.96)); color: white; padding: 26px 36px 18px; border-bottom: 1px solid var(--line); }}
    h1 {{ margin: 0 0 8px; font-size: 28px; letter-spacing: 0; color: #f2feff; text-shadow: 0 0 18px rgba(57,197,187,.42); }}
    header p {{ margin: 0; color: #9ccfd2; line-height: 1.55; max-width: 980px; }}
    nav {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 18px; }}
    .page-btn, .chart-btn {{
      border: 1px solid var(--line); background: rgba(8,18,25,.92); color: var(--ink); border-radius: 5px;
      padding: 8px 12px; cursor: pointer;
    }}
    .page-btn {{ background: transparent; color: #b8eef0; border-color: rgba(57,197,187,.35); }}
    .page-btn.active, .chart-btn.active {{ background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: #021113; border-color: var(--accent-2); box-shadow: 0 0 18px rgba(57,197,187,.28); }}
    main {{ padding: 24px 36px 42px; }}
    .page {{ display: none; }}
    .page.active {{ display: block; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .two {{ display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(320px, .8fr); gap: 16px; }}
    .panel, .metric {{ background: linear-gradient(180deg, rgba(13,24,32,.96), rgba(7,13,20,.96)); border: 1px solid var(--line); border-radius: 6px; box-shadow: 0 12px 34px rgba(0,0,0,.28), inset 0 1px 0 rgba(102,246,255,.08); }}
    .panel {{ padding: 18px; margin-bottom: 18px; }}
    .metric {{ padding: 14px; }}
    .label {{ color: var(--muted); font-size: 12px; }}
    .value {{ font-size: 24px; margin-top: 7px; font-weight: 700; }}
    h2 {{ margin: 0 0 14px; font-size: 20px; }}
    h3 {{ margin: 18px 0 8px; font-size: 16px; }}
    .toolbar {{ display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap: 12px; margin-bottom: 14px; }}
    select {{ width: 100%; padding: 9px 10px; border: 1px solid var(--line); border-radius: 5px; background: #071017; color: var(--ink); }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
    .chart-wrap {{ min-height: 390px; border: 1px solid var(--line); border-radius: 6px; background: linear-gradient(180deg, #061016, #03070b); padding: 12px; box-shadow: inset 0 0 32px rgba(57,197,187,.08); }}
    svg {{ width: 100%; height: 360px; display: block; }}
    .chart-readout {{ min-height: 28px; margin-bottom: 8px; color: var(--accent-2); font-size: 13px; letter-spacing: 0; display: flex; align-items: center; gap: 10px; }}
    .chart-readout strong {{ color: #f2feff; font-weight: 700; }}
    .contract-strip {{ display: grid; grid-template-columns: repeat(6, minmax(100px, 1fr)); gap: 10px; margin-top: 12px; }}
    .mini {{ background: var(--soft); border-radius: 5px; padding: 10px; }}
    .mini strong {{ display: block; font-size: 16px; margin-top: 4px; }}
    .note {{ color: var(--muted); line-height: 1.58; }}
    .callout {{ border-left: 4px solid var(--accent); background: rgba(57,197,187,.08); padding: 12px 14px; line-height: 1.6; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; font-size: 13px; background: #071017; color: var(--ink); }}
    th, td {{ border: 1px solid var(--line); padding: 7px 8px; text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: rgba(57,197,187,.13); color: #bffcff; }}
    .table-scroll {{ overflow: auto; }}
    ul {{ margin: 8px 0 0 20px; line-height: 1.65; }}
    @media (max-width: 960px) {{
      header, main {{ padding-left: 18px; padding-right: 18px; }}
      .grid, .toolbar, .contract-strip, .two {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>588000 科创50ETF期权研究工作台</h1>
    <p>真实期权链快照、单合约敏感性、报价质量与波动率研究设计。当前报告强调解释和展示，不把尚未验证的模型输出包装成交易结论。</p>
    <nav>
      <button class="page-btn active" data-page="desk">期权工作台</button>
      <button class="page-btn" data-page="vol">波动率状态</button>
      <button class="page-btn" data-page="quality">数据质量</button>
    </nav>
  </header>

  <main>
    <section id="desk" class="page active">
      <section class="grid">
        <div class="metric"><div class="label">标的</div><div class="value">{escape(str(underlying.get('symbol', '588000')))}</div></div>
        <div class="metric"><div class="label">当前价格</div><div class="value">{_num(underlying.get('price'), 3)}</div></div>
        <div class="metric"><div class="label">今日涨跌</div><div class="value">{_pct(underlying.get('change_pct'))}</div></div>
        <div class="metric"><div class="label">合约数量</div><div class="value">{len(enriched)}</div></div>
      </section>

      <section class="panel">
        <h2>单合约敏感性</h2>
        <p class="note">{escape(source_note)}</p>
        <div class="toolbar">
          <label><span class="label">方向</span><select id="typeSelect"></select></label>
          <label><span class="label">执行价</span><select id="strikeSelect"></select></label>
          <label><span class="label">具体合约</span><select id="contractSelect"></select></label>
          <label><span class="label">图表类型</span><select id="chartSelect"></select></label>
        </div>
        <div class="tabs">
          <button class="chart-btn active" data-chart="vol">期权价格 - 波动率</button>
          <button class="chart-btn" data-chart="spot">期权价格 - 标的价格</button>
          <button class="chart-btn" data-chart="time">期权价格 - 到期时间</button>
        </div>
        <div class="chart-wrap">
          <div id="chartReadout" class="chart-readout">移动鼠标查看横坐标与对应期权价格</div>
          <svg id="chart" viewBox="0 0 900 360" role="img"></svg>
        </div>
        <div class="contract-strip" id="contractMetrics"></div>
      </section>

      <section class="two">
        <div class="panel">
          <h2>持仓式诊断</h2>
          <p><strong>{escape(str(diagnosis['contract_code']))}</strong>：{escape(str(diagnosis['diagnosis']))}</p>
          <ul>{reasons}</ul>
        </div>
        <div class="panel">
          <h2>情景盈亏矩阵</h2>
          <p class="note">横轴为标的价格变化，纵轴为 IV 变化，数值为理论盈亏。当前以默认合约做展示，不构成交易建议。</p>
          <div class="table-scroll">{heat_display}</div>
        </div>
      </section>
    </section>

    <section id="vol" class="page">
      {_vol_metric_grid(vol_summary)}
      <section class="two">
        <div class="panel">
          <h2>基于 GARCH 的波动率状态</h2>
          <div class="callout">
            {_vol_narrative(vol_summary)}
          </div>
          {vol_cluster_html}
          <h3>状态定义</h3>
          <ul>
            <li>使用标的历史日收益率计算 rolling HV、EWMA vol 和轻量 GARCH(1,1) 条件波动率。</li>
            <li>按 GARCH 条件波动率的历史分位数划分状态：30% 以下为低波态，70% 以上为高波态，中间为中性。</li>
            <li>该状态描述“实际波动环境”，不直接预测涨跌方向，也不直接替代 IV 定价判断。</li>
          </ul>
          <h3>后续可扩展</h3>
          <ul>
            <li>把分位数划分替换为 KMeans、Gaussian Mixture 或 HMM。</li>
            <li>加入 IV 历史分位、skew 历史分位和成交量状态，形成多因子波动率聚类。</li>
            <li>用回归残差而非单日差值解释 IV 与实际波动率的偏离。</li>
          </ul>
        </div>
        <div class="panel">
          <h2>GARCH 波动率分位分布</h2>
          <div class="chart-wrap"><svg id="regimeChart" viewBox="0 0 700 360"></svg></div>
        </div>
      </section>
      <section class="two">
        <div class="panel">
          <h2>标的价格历史</h2>
          <div class="chart-wrap"><svg id="priceHistoryChart" viewBox="0 0 900 360"></svg></div>
        </div>
        <div class="panel">
          <h2>实际波动率曲线</h2>
          <div class="chart-wrap"><svg id="volHistoryChart" viewBox="0 0 700 360"></svg></div>
        </div>
      </section>
      <section class="panel">
        <h2>当前期权链期限结构</h2>
        <p class="note">这里展示的是当前快照的 ATM IV term structure，用于和实际波动率状态并列观察，但暂不直接生成策略判断。</p>
        <div class="chart-wrap"><svg id="expiryChart" viewBox="0 0 700 360"></svg></div>
      </section>
    </section>

    <section id="quality" class="page">
      <section class="grid">
        <div class="metric"><div class="label">可判断合约</div><div class="value">{stats['usable']}</div></div>
        <div class="metric"><div class="label">IV 成功</div><div class="value">{stats['iv_ok']}</div></div>
        <div class="metric"><div class="label">无 IV</div><div class="value">{stats['iv_missing']}</div></div>
        <div class="metric"><div class="label">到期日数量</div><div class="value">{stats['expiry_count']}</div></div>
      </section>
      <section class="two">
        <div class="panel">
          <h2>质量分布</h2>
          <div class="chart-wrap"><svg id="qualityChart" viewBox="0 0 700 360"></svg></div>
        </div>
        <div class="panel">
          <h2>期权链明细</h2>
          <div class="table-scroll">{display.to_html(index=False)}</div>
        </div>
      </section>
    </section>
  </main>

  <script>
    const contracts = {json.dumps(contracts, ensure_ascii=False)};
    const defaultContractCode = {json.dumps(default_contract_code, ensure_ascii=False)};
    const expiryData = {json.dumps(expiry_payload, ensure_ascii=False)};
    const qualityData = {json.dumps(quality_payload, ensure_ascii=False)};
    const volSeries = {json.dumps(vol_series_payload, ensure_ascii=False)};
    const regimeData = {json.dumps(regime_payload, ensure_ascii=False)};
    const chartMeta = {{
      vol: {{ label: "隐含波动率", y: "理论价格", xFmt: v => `${{(v * 100).toFixed(0)}}%` }},
      spot: {{ label: "标的价格", y: "理论价格", xFmt: v => v.toFixed(3) }},
      time: {{ label: "剩余天数", y: "理论价格", xFmt: v => `${{v.toFixed(0)}}天` }}
    }};
    const typeSelect = document.getElementById("typeSelect");
    const strikeSelect = document.getElementById("strikeSelect");
    const contractSelect = document.getElementById("contractSelect");
    const chartSelect = document.getElementById("chartSelect");
    let activeChart = "vol";
    let filtersInitialized = false;

    document.querySelectorAll(".page-btn").forEach(btn => btn.addEventListener("click", () => {{
      document.querySelectorAll(".page-btn").forEach(x => x.classList.toggle("active", x === btn));
      document.querySelectorAll(".page").forEach(x => x.classList.toggle("active", x.id === btn.dataset.page));
    }}));

    function optionLabel(type) {{ return type === "call" ? "认购 Call" : "认沽 Put"; }}
    function setOptions(select, values, formatter = v => v) {{
      const current = select.value;
      select.innerHTML = "";
      values.forEach(value => {{
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = formatter(value);
        select.appendChild(opt);
      }});
      if (values.includes(current)) select.value = current;
    }}
    function refreshFilters() {{
      const defaultContract = contracts.find(c => c.contract_code === defaultContractCode) || contracts.find(c => c.option_type === "call") || contracts[0];
      const types = [...new Set(contracts.map(c => c.option_type))];
      setOptions(typeSelect, types, optionLabel);
      if (!filtersInitialized && defaultContract && types.includes(defaultContract.option_type)) typeSelect.value = defaultContract.option_type;
      const byType = contracts.filter(c => c.option_type === typeSelect.value);
      const strikes = [...new Set(byType.map(c => String(c.strike)))].sort((a, b) => Number(a) - Number(b));
      setOptions(strikeSelect, strikes, v => Number(v).toFixed(3));
      if (!filtersInitialized && defaultContract) strikeSelect.value = String(defaultContract.strike);
      const filtered = byType.filter(c => String(c.strike) === strikeSelect.value);
      setOptions(contractSelect, filtered.map(c => c.contract_code));
      if (!filtersInitialized && defaultContract && filtered.some(c => c.contract_code === defaultContract.contract_code)) contractSelect.value = defaultContract.contract_code;
      filtersInitialized = true;
      drawSensitivity();
    }}
    function selectedContract() {{ return contracts.find(c => c.contract_code === contractSelect.value) || contracts[0]; }}
    function setActiveChart(next) {{
      activeChart = next;
      chartSelect.value = next;
      document.querySelectorAll(".chart-btn").forEach(btn => btn.classList.toggle("active", btn.dataset.chart === next));
      drawSensitivity();
    }}

    function drawSensitivity() {{
      const c = selectedContract();
      if (!c) return;
      const svg = document.getElementById("chart");
      drawLine(svg, c.curves[activeChart], chartMeta[activeChart],
        `${{optionLabel(c.option_type)}} K=${{Number(c.strike).toFixed(3)}} 到期=${{c.expiry}}`);
      document.getElementById("contractMetrics").innerHTML = [
        ["中间价", fmt(c.mid, 4)], ["IV", c.iv == null ? "N/A" : `${{(c.iv * 100).toFixed(2)}}%`],
        ["Delta", fmt(c.delta, 3)], ["Gamma", fmt(c.gamma, 3)], ["Vega/vol", fmt(c.vega, 4)], ["Theta/day", fmt(c.theta, 4)]
      ].map(([k, v]) => `<div class="mini"><span class="label">${{k}}</span><strong>${{v}}</strong></div>`).join("");
    }}

    function drawLine(svg, series, meta, title) {{
      const xs = series.map(p => p.x), ys = series.map(p => p.y);
      const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
      const pad = {{ left: 62, right: 22, top: 28, bottom: 48 }}, w = 900, h = 360;
      const xScale = x => pad.left + ((x - minX) / Math.max(maxX - minX, 1e-9)) * (w - pad.left - pad.right);
      const yScale = y => h - pad.bottom - ((y - minY) / Math.max(maxY - minY, 1e-9)) * (h - pad.top - pad.bottom);
      const path = series.map((p, i) => `${{i === 0 ? "M" : "L"}} ${{xScale(p.x).toFixed(2)}} ${{yScale(p.y).toFixed(2)}}`).join(" ");
      const xTicks = [minX, (minX + maxX) / 2, maxX], yTicks = [minY, (minY + maxY) / 2, maxY];
      svg.innerHTML = `
        <rect width="${{w}}" height="${{h}}" fill="#03070b"></rect>
        <line x1="${{pad.left}}" y1="${{h - pad.bottom}}" x2="${{w - pad.right}}" y2="${{h - pad.bottom}}" stroke="#24545b"></line>
        <line x1="${{pad.left}}" y1="${{pad.top}}" x2="${{pad.left}}" y2="${{h - pad.bottom}}" stroke="#24545b"></line>
        ${{xTicks.map(t => `<text x="${{xScale(t)}}" y="${{h - 22}}" text-anchor="middle" font-size="12" fill="#7fa6ad">${{meta.xFmt(t)}}</text>`).join("")}}
        ${{yTicks.map(t => `<text x="${{pad.left - 10}}" y="${{yScale(t) + 4}}" text-anchor="end" font-size="12" fill="#7fa6ad">${{t.toFixed(4)}}</text>`).join("")}}
        <text x="${{w / 2}}" y="18" text-anchor="middle" font-size="15" font-weight="700" fill="#e6fbff">${{title}}</text>
        <path d="${{path}}" fill="none" stroke="#39c5bb" stroke-width="3"></path>
        ${{series.map(p => `<circle cx="${{xScale(p.x)}}" cy="${{yScale(p.y)}}" r="3" fill="#66f6ff"><title>${{meta.xFmt(p.x)}} / ${{p.y.toFixed(4)}}</title></circle>`).join("")}}
        <g class="coord-layer" style="display:none">
          <line class="coord-v" y1="${{pad.top}}" y2="${{h - pad.bottom}}" stroke="#66f6ff" stroke-dasharray="4 4" opacity=".72"></line>
          <line class="coord-h" x1="${{pad.left}}" x2="${{w - pad.right}}" stroke="#66f6ff" stroke-dasharray="4 4" opacity=".72"></line>
          <circle class="coord-dot" r="4" fill="#f6c453"></circle>
          <rect class="coord-box" width="118" height="26" rx="4" fill="#071017" stroke="#39c5bb" opacity="0.96"></rect>
          <text class="coord-text" fill="#e6fbff" font-size="12"></text>
        </g>
      `;
      if (svg.id === "chart") {{
        const readout = document.getElementById("chartReadout");
        const layer = svg.querySelector(".coord-layer");
        const vLine = svg.querySelector(".coord-v");
        const hLine = svg.querySelector(".coord-h");
        const dot = svg.querySelector(".coord-dot");
        const box = svg.querySelector(".coord-box");
        const text = svg.querySelector(".coord-text");
        const xInv = px => minX + ((px - pad.left) / Math.max(w - pad.left - pad.right, 1e-9)) * (maxX - minX);
        const yInv = py => minY + ((h - pad.bottom - py) / Math.max(h - pad.top - pad.bottom, 1e-9)) * (maxY - minY);
        const updateReadout = (xVal, yVal) => {{
          if (readout) readout.innerHTML = `横坐标 <strong>${{meta.xFmt(xVal)}}</strong> 对应期权价格 <strong>${{yVal.toFixed(4)}}</strong>`;
        }};
        const midPoint = series[Math.floor(series.length / 2)];
        updateReadout(midPoint.x, midPoint.y);
        svg.onmousemove = event => {{
          const point = svg.createSVGPoint();
          point.x = event.clientX;
          point.y = event.clientY;
          const cursor = point.matrixTransform(svg.getScreenCTM().inverse());
          const cx = Math.min(Math.max(cursor.x, pad.left), w - pad.right);
          const cy = Math.min(Math.max(cursor.y, pad.top), h - pad.bottom);
          const xVal = xInv(cx);
          const yVal = yInv(cy);
          const label = `(${{meta.xFmt(xVal)}}, ${{yVal.toFixed(4)}})`;
          updateReadout(xVal, yVal);
          layer.style.display = "block";
          vLine.setAttribute("x1", cx);
          vLine.setAttribute("x2", cx);
          hLine.setAttribute("y1", cy);
          hLine.setAttribute("y2", cy);
          dot.setAttribute("cx", cx);
          dot.setAttribute("cy", cy);
          const labelX = Math.min(cx + 12, w - 128);
          const labelY = Math.max(cy - 34, 8);
          box.setAttribute("x", labelX);
          box.setAttribute("y", labelY);
          box.setAttribute("width", Math.max(118, label.length * 7 + 16));
          text.setAttribute("x", labelX + 8);
          text.setAttribute("y", labelY + 17);
          text.textContent = label;
        }};
        svg.onmouseleave = () => {{ layer.style.display = "none"; }};
      }} else {{
        svg.onmousemove = null;
        svg.onmouseleave = null;
      }}
    }}

    function drawBars(svg, rows, title, valueFmt) {{
      const w = 700, h = 360, pad = {{ left: 58, right: 20, top: 34, bottom: 72 }};
      if (!rows || rows.length === 0) {{
        svg.innerHTML = `<rect width="${{w}}" height="${{h}}" fill="#03070b"></rect><text x="${{w/2}}" y="${{h/2}}" text-anchor="middle" fill="#7fa6ad">暂无数据</text>`;
        return;
      }}
      const maxV = Math.max(...rows.map(r => r.value), 0.001);
      const bw = (w - pad.left - pad.right) / Math.max(rows.length, 1) * 0.68;
      svg.innerHTML = `<rect width="${{w}}" height="${{h}}" fill="#03070b"></rect><text x="${{w/2}}" y="20" text-anchor="middle" font-size="15" font-weight="700" fill="#e6fbff">${{title}}</text>`;
      rows.forEach((r, i) => {{
        const x = pad.left + i * ((w - pad.left - pad.right) / rows.length) + bw * 0.2;
        const bh = r.value / maxV * (h - pad.top - pad.bottom);
        const y = h - pad.bottom - bh;
        svg.innerHTML += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{bh}}" fill="#39c5bb"></rect>
          <text x="${{x + bw/2}}" y="${{y - 6}}" text-anchor="middle" font-size="11" fill="#e6fbff">${{valueFmt(r.value)}}</text>
          <text x="${{x + bw/2}}" y="${{h - 48}}" text-anchor="middle" font-size="11" fill="#7fa6ad" transform="rotate(-25 ${{x + bw/2}} ${{h - 48}})">${{r.label}}</text>`;
      }});
    }}

    function drawHistoryLine(svg, rows, key, title, valueFmt) {{
      const series = (rows || []).filter(r => r[key] != null).map((r, i) => ({{ x: i, y: r[key], label: r.date }}));
      if (series.length === 0) {{
        svg.innerHTML = `<rect width="700" height="360" fill="#03070b"></rect><text x="350" y="180" text-anchor="middle" fill="#7fa6ad">暂无历史数据</text>`;
        return;
      }}
      drawLine(svg, series, {{ label: "日期", y: title, xFmt: v => series[Math.min(Math.round(v), series.length - 1)].label }}, title);
    }}

    function drawVolLines(svg, rows) {{
      const keys = [["hv20", "#39c5bb"], ["ewma", "#f6c453"], ["garch", "#38e6a7"]];
      const series = [];
      keys.forEach(([key, color]) => {{
        (rows || []).forEach((r, i) => {{
          if (r[key] != null) series.push({{ key, color, x: i, y: r[key], label: r.date }});
        }});
      }});
      if (series.length === 0) {{
        svg.innerHTML = `<rect width="700" height="360" fill="#03070b"></rect><text x="350" y="180" text-anchor="middle" fill="#7fa6ad">暂无历史波动率数据</text>`;
        return;
      }}
      const w = 700, h = 360, pad = {{ left: 62, right: 22, top: 34, bottom: 52 }};
      const maxX = Math.max(...series.map(p => p.x)), minY = Math.min(...series.map(p => p.y)), maxY = Math.max(...series.map(p => p.y));
      const xScale = x => pad.left + x / Math.max(maxX, 1) * (w - pad.left - pad.right);
      const yScale = y => h - pad.bottom - ((y - minY) / Math.max(maxY - minY, 1e-9)) * (h - pad.top - pad.bottom);
      svg.innerHTML = `<rect width="${{w}}" height="${{h}}" fill="#03070b"></rect><text x="${{w/2}}" y="20" text-anchor="middle" font-size="15" font-weight="700" fill="#e6fbff">HV20 / EWMA / GARCH</text>`;
      keys.forEach(([key, color], idx) => {{
        const points = series.filter(p => p.key === key);
        const path = points.map((p, i) => `${{i === 0 ? "M" : "L"}} ${{xScale(p.x).toFixed(2)}} ${{yScale(p.y).toFixed(2)}}`).join(" ");
        svg.innerHTML += `<path d="${{path}}" fill="none" stroke="${{color}}" stroke-width="2.5"></path>
          <text x="${{pad.left + idx * 90}}" y="${{h - 16}}" font-size="12" fill="${{color}}">${{key}}</text>`;
      }});
      [minY, (minY + maxY) / 2, maxY].forEach(t => {{
        svg.innerHTML += `<text x="${{pad.left - 10}}" y="${{yScale(t)+4}}" text-anchor="end" font-size="12" fill="#7fa6ad">${{(t*100).toFixed(1)}}%</text>`;
      }});
    }}

    function fmt(v, n) {{ return v == null || Number.isNaN(v) ? "N/A" : Number(v).toFixed(n); }}
    typeSelect.addEventListener("change", refreshFilters);
    strikeSelect.addEventListener("change", refreshFilters);
    contractSelect.addEventListener("change", drawSensitivity);
    chartSelect.addEventListener("change", e => setActiveChart(e.target.value));
    document.querySelectorAll(".chart-btn").forEach(btn => btn.addEventListener("click", () => setActiveChart(btn.dataset.chart)));
    setOptions(chartSelect, ["vol", "spot", "time"], v => v === "vol" ? "期权价格 - 波动率" : v === "spot" ? "期权价格 - 标的价格" : "期权价格 - 到期时间");
    refreshFilters();
    drawBars(document.getElementById("expiryChart"), expiryData, "各到期日 ATM IV", v => `${{(v * 100).toFixed(1)}}%`);
    drawBars(document.getElementById("qualityChart"), qualityData, "IV 状态分布", v => String(v));
    drawBars(document.getElementById("regimeChart"), regimeData, "GARCH 状态样本分布", v => String(v));
    drawHistoryLine(document.getElementById("priceHistoryChart"), volSeries, "close", "标的收盘价", v => Number(v).toFixed(3));
    drawVolLines(document.getElementById("volHistoryChart"), volSeries);
  </script>
</body>
</html>"""


def _display_table(enriched: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "contract_code",
        "option_type",
        "strike",
        "expiry",
        "mid",
        "spread_pct",
        "volume",
        "iv",
        "iv_status",
        "delta",
        "gamma",
        "vega",
        "theta",
        "diagnosis",
        "quote_quality",
    ]
    existing = [col for col in cols if col in enriched.columns]
    display = enriched[existing].copy()
    for col in ["mid", "spread_pct", "iv", "delta", "gamma", "vega", "theta"]:
        if col in display.columns:
            display[col] = pd.to_numeric(display[col], errors="coerce").round(4)
    return display


def _heat_table(heat: pd.DataFrame) -> str:
    heat_display = heat.copy()
    heat_display.index = [f"{x:+.0%}" for x in heat_display.index]
    heat_display.columns = [f"{x:+.0%}" for x in heat_display.columns]
    return heat_display.round(2).to_html()


def _contract_payload(enriched: pd.DataFrame, underlying_price: float) -> list[dict[str, object]]:
    payload: list[dict[str, object]] = []
    for _, row in enriched.iterrows():
        sigma = _safe_float(row.get("iv")) or 0.30
        T = _safe_float(row.get("T")) or max(int(row.get("days_to_expiry", 1)), 1) / 365.0
        payload.append(
            {
                "contract_code": str(row["contract_code"]),
                "option_type": str(row["option_type"]),
                "strike": float(row["strike"]),
                "expiry": str(row["expiry"]),
                "mid": _safe_float(row.get("mid")),
                "iv": _safe_float(row.get("iv")),
                "delta": _safe_float(row.get("delta")),
                "gamma": _safe_float(row.get("gamma")),
                "vega": _safe_float(row.get("vega")),
                "theta": _safe_float(row.get("theta")),
                "curves": {
                    "vol": _vol_curve(row, underlying_price, T),
                    "spot": _spot_curve(row, underlying_price, sigma, T),
                    "time": _time_curve(row, underlying_price, sigma),
                },
            }
        )
    return payload


def _vol_curve(row: pd.Series, underlying_price: float, T: float) -> list[dict[str, float]]:
    return [
        {"x": sigma, "y": price_with_greeks(str(row["option_type"]), underlying_price, float(row["strike"]), T, 0.018, 0.0, sigma).price}
        for sigma in [0.10 + i * 0.05 for i in range(15)]
    ]


def _spot_curve(row: pd.Series, underlying_price: float, sigma: float, T: float) -> list[dict[str, float]]:
    points = []
    for i in range(17):
        spot = underlying_price * (1.0 - 0.08 + i * 0.01)
        points.append({"x": spot, "y": price_with_greeks(str(row["option_type"]), spot, float(row["strike"]), T, 0.018, 0.0, sigma).price})
    return points


def _time_curve(row: pd.Series, underlying_price: float, sigma: float) -> list[dict[str, float]]:
    max_days = max(int(row.get("days_to_expiry", 1)), 1)
    step = max(max_days // 14, 1)
    return [
        {"x": float(day), "y": price_with_greeks(str(row["option_type"]), underlying_price, float(row["strike"]), day / 365.0, 0.018, 0.0, sigma).price}
        for day in sorted(set(list(range(1, max_days + 1, step)) + [max_days]))
    ]


def _quality_stats(enriched: pd.DataFrame) -> dict[str, int]:
    return {
        "usable": int((enriched["quote_quality"] == "可判断").sum()) if "quote_quality" in enriched.columns else 0,
        "iv_ok": int((enriched["iv_status"] == "ok").sum()) if "iv_status" in enriched.columns else int(enriched["iv"].notna().sum()),
        "iv_missing": int(enriched["iv"].isna().sum()) if "iv" in enriched.columns else 0,
        "expiry_count": int(enriched["expiry"].nunique()) if "expiry" in enriched.columns else 0,
    }


def _expiry_payload(enriched: pd.DataFrame) -> list[dict[str, object]]:
    if "atm_iv" not in enriched.columns:
        return []
    grouped = enriched.dropna(subset=["atm_iv"]).groupby("expiry")["atm_iv"].mean().reset_index()
    return [{"label": str(row["expiry"]), "value": float(row["atm_iv"])} for _, row in grouped.iterrows()]


def _quality_payload(stats: dict[str, int]) -> list[dict[str, object]]:
    return [
        {"label": "IV ok", "value": stats["iv_ok"]},
        {"label": "No IV", "value": stats["iv_missing"]},
        {"label": "Usable", "value": stats["usable"]},
    ]


def _load_volatility_frame() -> pd.DataFrame:
    path = ROOT / "storage" / "underlying_volatility.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"])
    if "future_1d_return" not in frame.columns:
        frame["future_1d_return"] = frame["close"].astype(float).shift(-1) / frame["close"].astype(float) - 1.0
    if "future_5d_return" not in frame.columns:
        frame["future_5d_return"] = frame["close"].astype(float).shift(-5) / frame["close"].astype(float) - 1.0
    if "vol_regime" not in frame.columns or "vol_percentile" not in frame.columns:
        frame = add_volatility_regime(frame)
    if "kmeans_vol_regime" not in frame.columns or "directional_kmeans_regime" not in frame.columns:
        frame = add_kmeans_volatility_regimes(frame)
    return frame.sort_values("date").reset_index(drop=True)


def _vol_cluster_interpretation(frame: pd.DataFrame, summary: dict[str, object]) -> str:
    if frame.empty or not summary:
        return ""

    kmeans_state = str(summary.get("kmeans_vol_regime") or "unknown")
    directional_state = str(summary.get("directional_kmeans_regime") or "unknown")
    kmeans_rows = _state_interpretation_rows(frame, "kmeans_vol_regime", kmeans_state)
    directional_rows = _state_interpretation_rows(frame, "directional_kmeans_regime", directional_state)
    tests = [
        _test_row(
            frame,
            label="整体高波 vs 低波",
            state_col="kmeans_vol_regime",
            left_state="high_vol",
            right_state="low_vol",
            forward_col="future_1d_return",
            horizon="次日",
        ),
        _test_row(
            frame,
            label="上涨高波 vs 上涨低波",
            state_col="directional_kmeans_regime",
            left_state="up_high_vol",
            right_state="up_low_vol",
            forward_col="future_1d_return",
            horizon="次日",
        ),
        _test_row(
            frame,
            label="下跌高波 vs 下跌低波",
            state_col="directional_kmeans_regime",
            left_state="down_high_vol",
            right_state="down_low_vol",
            forward_col="future_1d_return",
            horizon="次日",
        ),
    ]
    test_items = "".join(tests)

    return f"""
          <h3>波动率聚类解读</h3>
          <div class="callout">
            <p>当前 KMeans 状态为 <strong>{escape(_regime_zh(kmeans_state))}</strong>，方向拆分状态为 <strong>{escape(_directional_regime_zh(directional_state))}</strong>。这里的“期望走向”来自历史同类状态后的平均收益和上涨概率，只作为状态解释，不作为交易信号。</p>
            {_state_table('当前整体聚类状态后续表现', kmeans_rows)}
            {_state_table('当前方向聚类状态后续表现', directional_rows)}
            <h3>次日均值差异检验</h3>
            <ul>{test_items}</ul>
          </div>
    """


def _state_interpretation_rows(frame: pd.DataFrame, state_col: str, state: str) -> list[dict[str, object]]:
    rows = []
    for label, forward_col in [("次日", "future_1d_return"), ("未来 5 日", "future_5d_return")]:
        stats = volatility_state_summary(frame, state_col=state_col, forward_return_col=forward_col)
        if stats.empty:
            continue
        match = stats[stats["state"] == state]
        if match.empty:
            continue
        row = match.iloc[0]
        rows.append(
            {
                "horizon": label,
                "count": int(row["count"]),
                "expected": row["expected_5d_return"],
                "median": row["median_5d_return"],
                "positive_rate": row["positive_rate"],
            }
        )
    return rows


def _state_table(title: str, rows: list[dict[str, object]]) -> str:
    if not rows:
        return f"<p>{escape(title)}：暂无足够历史样本。</p>"
    body = "".join(
        "<tr>"
        f"<td>{escape(str(row['horizon']))}</td>"
        f"<td>{row['count']}</td>"
        f"<td>{_pct(row['expected'])}</td>"
        f"<td>{_pct(row['median'])}</td>"
        f"<td>{_pct(row['positive_rate'])}</td>"
        "</tr>"
        for row in rows
    )
    return f"""
            <h3>{escape(title)}</h3>
            <table>
              <thead><tr><th>窗口</th><th>样本数</th><th>期望收益</th><th>中位数</th><th>上涨概率</th></tr></thead>
              <tbody>{body}</tbody>
            </table>
    """


def _test_row(
    frame: pd.DataFrame,
    *,
    label: str,
    state_col: str,
    left_state: str,
    right_state: str,
    forward_col: str,
    horizon: str,
) -> str:
    result = welch_t_test_by_state(
        frame,
        state_col=state_col,
        left_state=left_state,
        right_state=right_state,
        forward_return_col=forward_col,
    )
    if result.get("error"):
        return f"<li>{escape(label)}：样本不足，暂不检验。</li>"
    p_value = _safe_float(result.get("p_value_approx"))
    return (
        f"<li>{escape(label)}（{escape(horizon)}）：均值差 {_pct(result.get('mean_diff'))}，"
        f"t={float(result['t_stat']):.3f}，p≈{p_value:.3f}，"
        f"p 值区间：{escape(_p_value_bucket(p_value))}，"
        f"样本 {result['left_count']}/{result['right_count']}。</li>"
    )


def _p_value_bucket(p_value: float | None) -> str:
    if p_value is None:
        return "未知"
    if p_value < 0.01:
        return "1% 显著区间"
    if p_value < 0.05:
        return "5% 显著区间"
    if p_value < 0.10:
        return "10% 弱显著区间"
    return "不显著区间（>10%）"


def _vol_metric_grid(summary: dict[str, object]) -> str:
    if not summary:
        return """
      <section class="panel">
        <h2>实际波动率状态</h2>
        <p class="note">尚未生成标的历史波动率数据。请先运行 python jobs/ingest_underlying_history.py --symbol 588000 --start-date 20220101。</p>
      </section>
        """
    return f"""
      <section class="grid">
        <div class="metric"><div class="label">波动率状态</div><div class="value">{_regime_zh(summary.get('vol_regime'))}</div></div>
        <div class="metric"><div class="label">GARCH 分位</div><div class="value">{_pct(summary.get('vol_percentile'))}</div></div>
        <div class="metric"><div class="label">GARCH Vol</div><div class="value">{_pct(summary.get('garch11_vol'))}</div></div>
        <div class="metric"><div class="label">HV 20d</div><div class="value">{_pct(summary.get('hv_20d'))}</div></div>
        <div class="metric"><div class="label">KMeans Regime</div><div class="value">{_regime_zh(summary.get('kmeans_vol_regime'))}</div></div>
        <div class="metric"><div class="label">Directional Regime</div><div class="value">{_directional_regime_zh(summary.get('directional_kmeans_regime'))}</div></div>
      </section>
    """


def _vol_narrative(summary: dict[str, object]) -> str:
    if not summary:
        return "尚未生成历史实际波动率数据。当前页面先保留结构，生成数据后会展示 GARCH 条件波动率状态。"
    regime = _regime_zh(summary.get("vol_regime"))
    pct = _pct(summary.get("vol_percentile"))
    garch = _pct(summary.get("garch11_vol"))
    date_text = escape(str(summary.get("date", "")))
    return (
        f"截至 {date_text}，GARCH(1,1) 条件波动率为 {garch}，处于历史样本的 {pct} 分位，"
        f"当前被标记为“{regime}”。这个状态只描述实际波动环境，不表示方向预测。"
    )


def _vol_series_payload(frame: pd.DataFrame, max_points: int = 260) -> list[dict[str, object]]:
    if frame.empty:
        return []
    data = frame.tail(max_points).copy()
    return [
        {
            "date": pd.to_datetime(row["date"]).date().isoformat(),
            "close": _safe_float(row.get("close")),
            "hv20": _safe_float(row.get("hv_20d")),
            "ewma": _safe_float(row.get("ewma_vol")),
            "garch": _safe_float(row.get("garch11_vol")),
            "percentile": _safe_float(row.get("vol_percentile")),
            "regime": str(row.get("vol_regime", "unknown")),
        }
        for _, row in data.iterrows()
    ]


def _regime_payload(frame: pd.DataFrame) -> list[dict[str, object]]:
    if frame.empty or "vol_regime" not in frame.columns:
        return []
    counts = frame["vol_regime"].fillna("unknown").value_counts().to_dict()
    order = ["low_vol", "neutral_vol", "high_vol", "unknown"]
    return [{"label": _regime_zh(key), "value": int(counts.get(key, 0))} for key in order if counts.get(key, 0)]


def _regime_zh(value: object) -> str:
    mapping = {
        "low_vol": "低波态",
        "neutral_vol": "中性波态",
        "high_vol": "高波态",
        "unknown": "未知",
    }
    return mapping.get(str(value), "未知")


def _directional_regime_zh(value: object) -> str:
    mapping = {
        "up_low_vol": "上涨 / 低波",
        "up_high_vol": "上涨 / 高波",
        "down_low_vol": "下跌 / 低波",
        "down_high_vol": "下跌 / 高波",
        "unknown": "未知",
    }
    return mapping.get(str(value), "未知")


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _num(value: object, digits: int) -> str:
    value = _safe_float(value)
    return "N/A" if value is None else f"{value:.{digits}f}"


def _pct(value: object) -> str:
    value = _safe_float(value)
    return "N/A" if value is None else f"{value * 100:.2f}%"


if __name__ == "__main__":
    main()
