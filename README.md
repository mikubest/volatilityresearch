# 科创50ETF期权研究与自动化分析

围绕上交所 `588000` 科创50ETF期权的本地研究原型。项目用于理解期权价格、隐含波动率、Greeks、买卖价差与流动性，不构成交易建议，也不包含自动下单。

## 第一版能力

- 使用样例数据跑通完整分析流程
- 可选使用 AkShare 拉取 ETF 与期权链数据
- Black-Scholes-Merton 定价，支持认购和认沽
- 隐含波动率反解
- Delta / Gamma / Vega / Theta 计算
- 期权链质量过滤与估值标签
- 单个持仓诊断
- 标的变化、IV 变化、时间流逝情景矩阵
- Streamlit 仪表盘入口

## 安装

建议使用 Python 3.10+。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果暂时不安装 Streamlit / Plotly / AkShare，也可以先运行测试和核心脚本。

## 运行测试

```powershell
python -m unittest discover -s tests
```

## 运行仪表盘

```powershell
streamlit run app/dashboard.py
```

默认使用样例数据。若本地安装了 AkShare，可在侧边栏切换为实时数据源。AkShare 接口字段可能会随版本变化，第一版会尽量做字段兼容；若实时接口不可用，仪表盘会退回样例数据。

## 命令行生成一次快照

```powershell
python jobs/daily_update.py
```

输出文件默认写入 `storage/latest_analysis.csv`。

## 拉取并保存行情快照

第一版已经支持把标准化后的行情和模型结果保存到 SQLite：

```powershell
python jobs/ingest_market_data.py --source sample --symbol 588000
```

如果已经安装 AkShare，可以尝试：

```powershell
python jobs/ingest_market_data.py --source akshare --symbol 588000
```

真实 AkShare 数据需要安装依赖：

```powershell
pip install -r requirements.txt
```

安装后再运行：

```powershell
python jobs/ingest_market_data.py --source akshare --symbol 588000
```

数据库默认写入：

```text
storage/quotes.sqlite
```

查看最近一次数据质量：

```powershell
python jobs/data_quality_report.py --symbol 588000
```

如果 AkShare 回退到样例数据，可以单独检查接口可达性：

```powershell
python jobs/check_data_source.py --symbol 588000
```

## 标的实际波动率

拉取 `588000` 历史日线并计算实际波动率：

```powershell
python jobs/ingest_underlying_history.py --symbol 588000 --start-date 20220101
```

输出包括：

- rolling 5/10/20/60 日历史波动率
- EWMA 波动率
- 轻量 GARCH(1,1) 一步预测波动率
- KMeans 波动率状态聚类
- 区分上涨/下跌后的 KMeans 高低波状态
- 次日收益率和未来 5 日收益率，用于观察不同波动率状态后的市场移动

结果写入：

```text
storage/underlying_volatility.csv
storage/quotes.sqlite
```

如果已经运行过期权链入库，可以对比最新 ATM IV 与实际波动率：

```powershell
python jobs/volatility_report.py --symbol 588000
```

该报告会同时输出分位数规则状态、KMeans 状态、区分上涨/下跌后的 KMeans 状态，并分别统计各状态次日和未来 5 日的期望收益率、中位数收益率、上涨概率，以及高波 vs 低波的 Welch t 检验近似 p 值。

HTML 报告的“波动率状态”页会读取 `storage/underlying_volatility.csv`，并展示：

- 当前 GARCH 条件波动率
- GARCH 历史分位数
- 低波态 / 中性波态 / 高波态
- 标的价格历史
- HV20 / EWMA / GARCH 波动率曲线

当前状态划分使用分位数规则：GARCH 条件波动率低于 30% 分位为低波态，高于 70% 分位为高波态。

## 生成静态 HTML 报告

如果暂时没有安装 Streamlit / Plotly，可以先生成一个可直接打开的静态报告：

```powershell
python jobs/render_html_report.py
```

输出文件默认写入 `storage/latest_report.html`。

当前静态报告已经包含一个小型交互工作台：

- 方向筛选：认购 / 认沽
- 执行价筛选
- 具体合约筛选
- 三类可切换曲线：
  - 期权价格 - 波动率
  - 期权价格 - 标的价格
  - 期权价格 - 到期时间

如果 VSCode 里还没有配置 Python，可以先直接用浏览器打开生成的文件：

```text
storage/latest_report.html
```

## 每日自动研究报告

统一入口会串起行情快照、波动率数据、HTML 报告、结构化 JSON 和 Markdown 日报归档：

```powershell
python jobs/daily_report.py --source akshare --symbol 588000
```

如果本地暂时没有 AkShare 或网络环境，可以先用样例数据和已有历史波动率验证流程：

```powershell
python jobs/daily_report.py --source sample --skip-history --no-ai
```

输出目录：

```text
storage/reports/YYYY-MM-DD/
  588000_YYYY-MM-DD.html
  588000_YYYY-MM-DD.md
  588000_YYYY-MM-DD.json
```

同时会更新：

```text
storage/latest_report.html
storage/latest_report.md
```

AI 日报是可选能力。未设置 API key 时会自动生成规则版日报，不中断整个流程。

推荐把私有 API 配置写入本地文件。先复制示例文件：

```powershell
Copy-Item config.local.example.yaml config.local.yaml
```

然后编辑 `config.local.yaml`：

```yaml
data:
  source: "akshare"

ai:
  enabled: true
  provider: "deepseek"
  model: "deepseek-chat"
  api_key: "你的 DeepSeek API key"
```

`config.local.yaml` 已加入 `.gitignore`，不要提交或分享。配置好以后可以直接运行：

```powershell
python jobs/daily_report.py
```

使用 DeepSeek 生成日报：

```powershell
$env:DEEPSEEK_API_KEY="你的 DeepSeek API key"
$env:AI_PROVIDER="deepseek"
$env:DEEPSEEK_MODEL="deepseek-chat"
python jobs/daily_report.py --source akshare --symbol 588000 --ai-provider deepseek --ai-model deepseek-chat
```

使用 OpenAI 生成日报：

```powershell
$env:OPENAI_API_KEY="你的 API key"
$env:OPENAI_MODEL="gpt-5.4-mini"
python jobs/daily_report.py --source akshare --symbol 588000 --ai-provider openai
```

云端部署时，建议先用 `cron` 或 `systemd timer` 每日运行一次该命令，并把 `storage/reports/` 同步到云盘、对象存储或静态站点。生产环境建议开启日志和失败告警，确认 AkShare 数据源异常时不会静默产出误导性报告。

## 持仓配置

复制 `config.example.yaml` 为 `config.yaml`，填入你关注的合约代码、买入价和数量。仪表盘会优先读取该文件；没有配置时使用样例持仓。

## 项目结构

```text
optionsresearch/
  README.md
  requirements.txt
  config.example.yaml
  data/
    akshare_client.py
    sample_data.py
  model/
    bs.py
    implied_vol.py
    surface.py
    scenario.py
  app/
    dashboard.py
  jobs/
    daily_update.py
    push_report.py
  storage/
  tests/
```

## 重要原则

- 模型输出是研究辅助，不是买卖建议。
- 对买卖价差过大、成交量过低、无有效报价的合约，优先标记为报价质量差。
- 不只用单一理论价判断贵便宜，而是结合 IV、同期限平值 IV、历史波动率、买卖价差、Vega/Theta 暴露。
- “标的下跌但认沽不涨”应拆解为 Delta/Gamma、IV、Theta、买卖价差、流动性和报价滞后等因素。
