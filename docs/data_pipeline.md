# Data Pipeline

当前数据管道目标是先把真实行情落地，而不是直接做预测。

## 输入源

- `sample`：内置样例数据，用于无网络、无 AkShare 环境下验证流程
- `akshare`：尝试读取 AkShare 实时 ETF 和期权链数据；失败时自动回退样例数据

## 标准化字段

期权链统一为：

```text
contract_code
option_type
strike
expiry
last
bid
ask
volume
open_interest
```

模型层补充：

```text
mid
spread
spread_pct
iv
atm_iv
iv_vs_atm
iv_vs_hv
theoretical_price
delta
gamma
vega
theta
quote_quality
diagnosis
```

## SQLite 表

- `ingest_runs`：每次拉取任务
- `underlying_quotes`：标的 ETF 快照
- `option_quotes`：期权报价快照
- `option_metrics`：IV、Greeks、估值与质量标签

## 常用命令

样例数据入库：

```powershell
python jobs/ingest_market_data.py --source sample --symbol 588000
```

AkShare 数据入库：

```powershell
python jobs/ingest_market_data.py --source akshare --symbol 588000
```

查看数据质量：

```powershell
python jobs/data_quality_report.py --symbol 588000
```

检查 AkShare 相关接口：

```powershell
python jobs/check_data_source.py --symbol 588000
```

## 下一步

GARCH 和波动率聚类需要连续历史数据。下一阶段应增加：

- 标的 ETF 日线历史表
- ATM IV 时间序列表
- skew 时间序列表
- 每日 realized volatility / EWMA volatility

当前已经支持标的 ETF 日线、rolling HV、EWMA vol 和轻量 GARCH(1,1) vol 入库：

```powershell
python jobs/ingest_underlying_history.py --symbol 588000 --start-date 20220101
python jobs/volatility_report.py --symbol 588000
```
