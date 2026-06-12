from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from data.market_data import load_market_snapshot
from data.underlying_history import get_underlying_history
from jobs import render_html_report
from model.surface import enrich_option_chain
from model.volatility import add_realized_volatility, volatility_state_summary, welch_t_test_by_state
from storage.sqlite_store import SQLiteStore, utc_now_iso


DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


def main() -> None:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=str(ROOT / "config.local.yaml"))
    config_args, _ = config_parser.parse_known_args()
    config = _load_config(Path(config_args.config))
    default_provider = os.environ.get("AI_PROVIDER") or _config_get(config, "ai", "provider", default="openai")
    default_source = _config_get(config, "data", "source", default="sample")

    parser = argparse.ArgumentParser(description="Run the daily ETF option research pipeline and archive reports.")
    parser.add_argument("--config", default=str(ROOT / "config.local.yaml"), help="Private local YAML config path.")
    parser.add_argument("--symbol", default=_config_get(config, "market", "underlying", default="588000"))
    parser.add_argument("--source", choices=["sample", "akshare"], default=default_source)
    parser.add_argument("--start-date", default="20220101")
    parser.add_argument("--end-date", default=date.today().strftime("%Y%m%d"))
    parser.add_argument("--db", default=str(ROOT / "storage" / "quotes.sqlite"))
    parser.add_argument("--analysis-csv", default=str(ROOT / "storage" / "latest_analysis.csv"))
    parser.add_argument("--vol-csv", default=str(ROOT / "storage" / "underlying_volatility.csv"))
    parser.add_argument("--reports-dir", default=str(ROOT / "storage" / "reports"))
    parser.add_argument("--risk-free-rate", type=float, default=_config_get(config, "market", "risk_free_rate", default=0.018))
    parser.add_argument("--dividend-yield", type=float, default=_config_get(config, "market", "dividend_yield", default=0.0))
    parser.add_argument("--historical-volatility", type=float, default=_config_get(config, "market", "historical_volatility", default=0.28))
    parser.add_argument("--max-spread-pct", type=float, default=_config_get(config, "data", "max_spread_pct", default=0.25))
    parser.add_argument("--min-volume", type=int, default=_config_get(config, "data", "min_volume", default=10))
    parser.add_argument("--skip-history", action="store_true", help="Skip underlying history update and reuse existing volatility CSV.")
    parser.add_argument("--strict-history", action="store_true", help="Fail if underlying history update fails.")
    parser.add_argument("--no-ai", action="store_true", help="Do not call the AI API even when OPENAI_API_KEY is set.")
    parser.add_argument("--ai-provider", choices=["openai", "deepseek"], default=default_provider)
    parser.add_argument("--ai-model", default=None)
    args = parser.parse_args()
    args.config_data = config
    args.ai_model = args.ai_model or _default_ai_model(args.ai_provider, config)
    args.ai_api_key = _resolve_ai_api_key(args.ai_provider, config)

    result = run_daily_report(args)
    print(f"Report date: {result['report_date']}")
    print(f"Market source: {result['market_source']}")
    print(f"History status: {result['history_status']}")
    print(f"AI status: {result['ai_status']}")
    print(f"Archived HTML: {result['html_report']}")
    print(f"Archived Markdown: {result['markdown_report']}")
    print(f"Archived context: {result['context_json']}")


def run_daily_report(args: argparse.Namespace) -> dict[str, str]:
    report_date = date.today().isoformat()
    report_dir = Path(args.reports_dir) / report_date
    report_dir.mkdir(parents=True, exist_ok=True)

    market_source = _ingest_market(args)
    history_status = _update_history(args)

    render_html_report.main()
    latest_html = ROOT / "storage" / "latest_report.html"
    archived_html = report_dir / f"{args.symbol}_{report_date}.html"
    if latest_html.exists():
        shutil.copyfile(latest_html, archived_html)

    context = build_report_context(
        symbol=args.symbol,
        db_path=Path(args.db),
        analysis_csv=Path(args.analysis_csv),
        vol_csv=Path(args.vol_csv),
        report_date=report_date,
        market_source=market_source,
        history_status=history_status,
    )
    context_path = report_dir / f"{args.symbol}_{report_date}.json"
    context_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")

    markdown, ai_status = generate_markdown_report(
        context,
        use_ai=not args.no_ai,
        provider=args.ai_provider,
        model=args.ai_model,
        api_key=getattr(args, "ai_api_key", None),
    )
    markdown_path = report_dir / f"{args.symbol}_{report_date}.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    latest_md = ROOT / "storage" / "latest_report.md"
    latest_md.write_text(markdown, encoding="utf-8")

    return {
        "report_date": report_date,
        "market_source": market_source,
        "history_status": history_status,
        "ai_status": ai_status,
        "html_report": str(archived_html),
        "markdown_report": str(markdown_path),
        "context_json": str(context_path),
    }


def build_report_context(
    *,
    symbol: str,
    db_path: Path,
    analysis_csv: Path,
    vol_csv: Path,
    report_date: str,
    market_source: str,
    history_status: str,
) -> dict[str, object]:
    store = SQLiteStore(db_path)
    quality = store.data_quality_summary(symbol)
    latest_options = store.latest_option_metrics(symbol)
    volatility = store.latest_volatility_metrics(symbol)
    atm = store.latest_atm_iv_by_expiry(symbol)

    option_summary = _option_summary(latest_options)
    vol_history = _load_vol_history(vol_csv)
    state_stats = _state_stats(vol_history)

    return {
        "report_date": report_date,
        "symbol": symbol,
        "market_source": market_source,
        "history_status": history_status,
        "data_files": {
            "analysis_csv": str(analysis_csv),
            "volatility_csv": str(vol_csv),
            "database": str(db_path),
        },
        "quality": quality,
        "latest_volatility": _json_safe(volatility),
        "atm_iv_by_expiry": _records(atm),
        "option_summary": option_summary,
        "state_stats": state_stats,
        "disclaimer": "研究辅助报告，不构成投资建议，不包含自动下单。",
    }


def _load_config(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _parse_simple_yaml(text)
    return data if isinstance(data, dict) else {}


def _parse_simple_yaml(text: str) -> dict[str, object]:
    config: dict[str, object] = {}
    current_section: dict[str, object] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            section = line[:-1].strip()
            current_section = {}
            config[section] = current_section
            continue
        if current_section is None or ":" not in line:
            continue
        key, raw_value = line.strip().split(":", 1)
        current_section[key.strip()] = _parse_simple_value(raw_value.strip())
    return config


def _parse_simple_value(value: str) -> object:
    value = value.strip()
    if len(value) >= 2 and value[0] in {"'", '"'} and value[-1] == value[0]:
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _config_get(config: dict[str, object], *keys: str, default: object = None) -> object:
    value: object = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _default_ai_model(provider: str, config: dict[str, object]) -> str:
    configured = _config_get(config, "ai", "model")
    if configured:
        return str(configured)
    if provider == "deepseek":
        return os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    return os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def _resolve_ai_api_key(provider: str, config: dict[str, object]) -> str | None:
    configured_key = _config_get(config, "ai", "api_key")
    if configured_key:
        return str(configured_key)
    configured_env = _config_get(config, "ai", "api_key_env")
    if configured_env:
        return os.environ.get(str(configured_env))
    if provider == "deepseek":
        return os.environ.get("DEEPSEEK_API_KEY")
    return os.environ.get("OPENAI_API_KEY")


def generate_markdown_report(
    context: dict[str, object],
    *,
    use_ai: bool,
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str]:
    fallback = _rule_based_markdown(context)
    if not use_ai:
        return fallback, "disabled"

    provider = provider.lower()
    if provider == "deepseek":
        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        model = model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    else:
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)

    if not api_key:
        return fallback, f"skipped_no_{provider}_api_key"

    prompt = _ai_prompt(context)
    try:
        if provider == "deepseek":
            text = _call_deepseek_chat_api(api_key=api_key, model=model, prompt=prompt)
        else:
            text = _call_openai_responses_api(api_key=api_key, model=model, prompt=prompt)
    except Exception as exc:
        return fallback + f"\n\n> AI 生成失败，已使用规则版日报。错误：`{exc}`\n", "failed_fallback_rule_based"
    return text, f"generated:{provider}:{model}"


def _ingest_market(args: argparse.Namespace) -> str:
    as_of = date.today()
    quote_time = utc_now_iso()
    snapshot = load_market_snapshot(args.symbol, source=args.source, as_of=as_of)
    enriched = enrich_option_chain(
        snapshot.option_chain,
        underlying_price=float(snapshot.underlying["price"]),
        as_of=as_of,
        risk_free_rate=args.risk_free_rate,
        dividend_yield=args.dividend_yield,
        historical_volatility=args.historical_volatility,
        max_spread_pct=args.max_spread_pct,
        min_volume=args.min_volume,
    )
    run_id = f"{as_of.isoformat()}-{uuid4().hex[:10]}"
    SQLiteStore(args.db).save_snapshot(
        run_id=run_id,
        symbol=args.symbol,
        source=snapshot.source,
        as_of=as_of.isoformat(),
        note=snapshot.note,
        underlying=snapshot.underlying,
        enriched_chain=enriched,
        quote_time=quote_time,
    )
    csv_path = Path(args.analysis_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return snapshot.source


def _update_history(args: argparse.Namespace) -> str:
    if args.skip_history:
        return "skipped"
    try:
        prices = get_underlying_history(args.symbol, start_date=args.start_date, end_date=args.end_date)
    except Exception as exc:
        if args.strict_history:
            raise
        if Path(args.vol_csv).exists():
            return f"failed_reused_existing:{exc}"
        return f"failed_no_existing_history:{exc}"

    vol = add_realized_volatility(prices)
    SQLiteStore(args.db).save_underlying_history(prices, vol)
    csv_path = Path(args.vol_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    vol.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return "updated"


def _load_vol_history(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        return frame
    if "future_1d_return" not in frame.columns:
        frame["future_1d_return"] = frame["close"].astype(float).shift(-1) / frame["close"].astype(float) - 1.0
    if "future_5d_return" not in frame.columns:
        frame["future_5d_return"] = frame["close"].astype(float).shift(-5) / frame["close"].astype(float) - 1.0
    return frame


def _option_summary(latest_options: pd.DataFrame) -> dict[str, object]:
    if latest_options.empty:
        return {}
    return {
        "contracts": int(len(latest_options)),
        "call_contracts": int((latest_options["option_type"] == "call").sum()),
        "put_contracts": int((latest_options["option_type"] == "put").sum()),
        "avg_iv": _safe_float(latest_options["iv"].mean()),
        "median_iv": _safe_float(latest_options["iv"].median()),
        "avg_spread_pct": _safe_float(latest_options["spread_pct"].mean()),
        "highest_iv_contracts": _records(
            latest_options.sort_values("iv", ascending=False)
            .head(5)[["contract_code", "option_type", "strike", "expiry", "iv", "spread_pct", "quote_quality"]]
        ),
        "widest_spread_contracts": _records(
            latest_options.sort_values("spread_pct", ascending=False)
            .head(5)[["contract_code", "option_type", "strike", "expiry", "iv", "spread_pct", "quote_quality"]]
        ),
    }


def _state_stats(frame: pd.DataFrame) -> dict[str, object]:
    if frame.empty:
        return {}
    stats: dict[str, object] = {}
    for label, col in [("1d", "future_1d_return"), ("5d", "future_5d_return")]:
        stats[label] = {
            "kmeans": _records(volatility_state_summary(frame, state_col="kmeans_vol_regime", forward_return_col=col)),
            "directional_kmeans": _records(
                volatility_state_summary(frame, state_col="directional_kmeans_regime", forward_return_col=col)
            ),
            "tests": {
                "high_vs_low": _json_safe(
                    welch_t_test_by_state(
                        frame,
                        state_col="kmeans_vol_regime",
                        left_state="high_vol",
                        right_state="low_vol",
                        forward_return_col=col,
                    )
                ),
                "up_high_vs_up_low": _json_safe(
                    welch_t_test_by_state(
                        frame,
                        state_col="directional_kmeans_regime",
                        left_state="up_high_vol",
                        right_state="up_low_vol",
                        forward_return_col=col,
                    )
                ),
                "down_high_vs_down_low": _json_safe(
                    welch_t_test_by_state(
                        frame,
                        state_col="directional_kmeans_regime",
                        left_state="down_high_vol",
                        right_state="down_low_vol",
                        forward_return_col=col,
                    )
                ),
            },
        }
    return stats


def _ai_prompt(context: dict[str, object]) -> str:
    return (
        "你是期权研究助理。请基于下面 JSON 生成一份中文每日研究报告，要求：\n"
        "1. 不构成投资建议，不给出买卖指令。\n"
        "2. 区分事实、模型状态、统计显著性和观察性判断。\n"
        "3. 报告结构包含：市场概况、期权链质量、波动率状态、KMeans 状态解读、异常点、明日关注。\n"
        "4. 如果统计检验不显著，要明确说明。\n"
        "5. 语言克制、专业、可复核。\n\n"
        f"JSON:\n{json.dumps(context, ensure_ascii=False, indent=2)}"
    )


def _call_openai_responses_api(*, api_key: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": "你生成严谨、克制的中文金融研究辅助报告。"},
            {"role": "user", "content": prompt},
        ],
        "max_output_tokens": 1800,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API HTTP {exc.code}: {body}") from exc
    return _extract_response_text(data)


def _call_deepseek_chat_api(*, api_key: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你生成严谨、克制的中文金融研究辅助报告。"},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1800,
        "temperature": 0.2,
    }
    request = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek API HTTP {exc.code}: {body}") from exc
    choices = data.get("choices", [])
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message", {})
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"].strip()
    raise RuntimeError("DeepSeek API response did not contain message content.")


def _extract_response_text(data: dict[str, object]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    chunks: list[str] = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    if chunks:
        return "\n".join(chunks).strip()
    raise RuntimeError("OpenAI API response did not contain text output.")


def _rule_based_markdown(context: dict[str, object]) -> str:
    vol = context.get("latest_volatility", {}) if isinstance(context.get("latest_volatility"), dict) else {}
    quality = context.get("quality", {}) if isinstance(context.get("quality"), dict) else {}
    option_summary = context.get("option_summary", {}) if isinstance(context.get("option_summary"), dict) else {}
    state_stats = context.get("state_stats", {}) if isinstance(context.get("state_stats"), dict) else {}
    return f"""# {context.get('symbol')} 期权每日研究报告

日期：{context.get('report_date')}

## 市场与数据

- 数据源：{context.get('market_source')}
- 历史波动率更新：{context.get('history_status')}
- 合约数量：{quality.get('contracts', 'N/A')}
- 可判断合约：{quality.get('usable_contracts', 'N/A')}
- 平均 IV：{_pct(option_summary.get('avg_iv'))}
- 平均买卖价差占比：{_pct(option_summary.get('avg_spread_pct'))}

## 波动率状态

- 最新日期：{vol.get('date', 'N/A')}
- 收盘价：{_fmt(vol.get('close'))}
- HV20：{_pct(vol.get('hv_20d'))}
- EWMA vol：{_pct(vol.get('ewma_vol'))}
- GARCH(1,1) vol：{_pct(vol.get('garch11_vol'))}
- 分位数状态：{vol.get('vol_regime', 'N/A')}
- KMeans 状态：{vol.get('kmeans_vol_regime', 'N/A')}
- 方向 KMeans 状态：{vol.get('directional_kmeans_regime', 'N/A')}

## KMeans 状态观察

{_state_markdown(state_stats)}

## 风险提示

本报告为研究辅助输出，不构成投资建议。统计检验未通过时，应视为观察性线索，而非可执行信号。
"""


def _state_markdown(state_stats: object) -> str:
    if not isinstance(state_stats, dict) or not state_stats:
        return "暂无足够状态统计数据。"
    lines: list[str] = []
    for horizon in ["1d", "5d"]:
        block = state_stats.get(horizon)
        if not isinstance(block, dict):
            continue
        lines.append(f"### 未来 {horizon} 收益")
        for row in block.get("directional_kmeans", []):
            lines.append(
                f"- {row.get('state')}: n={row.get('count')}, "
                f"期望={_pct(row.get('expected_5d_return'))}, "
                f"上涨概率={_pct(row.get('positive_rate'))}"
            )
        tests = block.get("tests", {})
        if isinstance(tests, dict):
            test = tests.get("up_high_vs_up_low", {})
            if isinstance(test, dict):
                lines.append(
                    f"- 上涨高波 vs 上涨低波：均值差={_pct(test.get('mean_diff'))}, "
                    f"p≈{_fmt(test.get('p_value_approx'))}"
                )
    return "\n".join(lines) if lines else "暂无足够状态统计数据。"


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    if frame.empty:
        return []
    return [_json_safe(row) for row in frame.to_dict(orient="records")]


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _fmt(value: object) -> str:
    value = _safe_float(value)
    return "N/A" if value is None else f"{value:.4f}"


def _pct(value: object) -> str:
    value = _safe_float(value)
    return "N/A" if value is None else f"{value * 100:.2f}%"


if __name__ == "__main__":
    main()
