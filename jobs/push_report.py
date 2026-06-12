from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_text_report(csv_path: str | Path = "storage/latest_analysis.csv") -> str:
    path = Path(csv_path)
    if not path.exists():
        return "尚未生成分析数据，请先运行 jobs/daily_update.py。"
    data = pd.read_csv(path)
    valid = data[data["quote_quality"] == "可判断"]
    atm_iv = valid["atm_iv"].dropna().astype(float).median() if not valid.empty else None
    expensive = valid[valid["diagnosis"] == "相对偏贵"].head(5)
    cheap = valid[valid["diagnosis"] == "相对偏便宜"].head(5)

    lines = ["588000 期权研究报告", "", f"合约数：{len(data)}", f"可判断合约数：{len(valid)}"]
    if atm_iv is not None:
        lines.append(f"平值 IV 中位数：{atm_iv * 100:.2f}%")
    if not expensive.empty:
        lines.append("")
        lines.append("相对偏贵合约：")
        for _, row in expensive.iterrows():
            lines.append(f"- {row['contract_code']} IV={row['iv'] * 100:.2f}% spread={row['spread_pct'] * 100:.1f}%")
    if not cheap.empty:
        lines.append("")
        lines.append("相对偏便宜合约：")
        for _, row in cheap.iterrows():
            lines.append(f"- {row['contract_code']} IV={row['iv'] * 100:.2f}% spread={row['spread_pct'] * 100:.1f}%")
    lines.append("")
    lines.append("提示：该报告用于研究辅助，不构成交易建议。")
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_text_report())
