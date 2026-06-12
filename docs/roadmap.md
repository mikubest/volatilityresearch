# Roadmap

## Phase 1 本地研究原型

- [x] 样例数据跑通完整流程
- [x] BSM 定价、Greeks、IV 反解
- [x] 报价质量过滤和估值标签
- [x] 单持仓诊断
- [x] 情景分析矩阵
- [x] Streamlit 仪表盘入口
- [ ] 实测并稳定适配 AkShare 588000 期权链字段
- [ ] 增加历史 IV 分位数

## Phase 2 自动化更新

- [x] SQLite 保存标的、期权链、IV、Greeks
- [x] 标的历史日线与实际波动率入库
- [ ] 盘中或每日定时任务
- [ ] 每日报告生成
- [ ] 企业微信 / Telegram / 邮件推送

## Phase 3 云端部署

- [ ] 云服务器部署脚本
- [ ] Streamlit 常驻服务
- [ ] cron 或 systemd timer
- [ ] 日志和失败告警
