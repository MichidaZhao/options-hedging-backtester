# 从合成 → 真实市场数据：连接与结论

> 日期：2026-07-22｜工程：`hedging_rebuild/`
> 状态：**沙箱已能直连 Yahoo Finance**，真实回测跑通，结论由真实标的路径 + 真实 IV + 真实成本驱动。

## 1. 怎么做到的（网络）
- 沙箱前有本地过滤代理（`127.0.0.1:7892`），放行 Yahoo Finance 的 `query1/query2.finance.yahoo.com`。
- 之前探测 Deribit 超时、Yahoo 返回 403 —— 403 是 Yahoo 反爬，**不是代理挡**；用 `yfinance`（自动处理 cookie/crumb）即可直连。
- `pip install yfinance` 成功（pypi 在放行名单），`yf.Ticker("SPY").history()` 与 `.option_chain()` 真实可用。

## 2. 复现步骤（你本机有网也行；沙箱现在也有网）
```bash
cd hedging_rebuild
python3 fetch_yfinance.py SPY 1y        # 抓真实快照 -> data/yfinance_snapshot.json
                                        #   含 1y 日线 + 3 个到期(29/57/85d) 期权链
PYTHONPATH=src python3 run_full_real.py # 建真实 IV 曲面 + 跑 4 策略真实回测 + 选择
```
输出：`results/smile_real.csv`、`results/backtest_real.csv`、`results/strategy_selection_real.csv`。

## 3. 真实数据结论（SPY，ATM 看跌/看涨，T≈29d，120 条 bootstrap 路径）

### 3.1 真实波动率曲面（捕捉微笑为真）
| 期限 | ATM IV | smile 区间 | |skew| |
|---|---|---|---|
| 29d | 15.5% | [11.4%, 69.5%] | 58.1% |
| 57d | 16.5% | [11.9%, 57.4%] | 45.6% |
| 85d | 17.6% | [12.7%, 53.0%] | 40.3% |

→ 简历"捕捉波动率微笑效应 / 连续曲面"现在由**真实期权报价**支撑，不是合成假设。

### 3.2 四类策略真实回测
| 策略 | CTC | CVaR95 | Sharpe |
|---|---|---|---|
| static | 3.71% | 21.80% | -6.67 |
| delta | 6.79% | **6.59%** | -18.21 |
| delta_gamma | 80.18% | 40.23% | -23.57 |
| delta_vega | 12.76% | 6.91% | -25.29 |

- **CVaR 尾部风险**：朴素 `delta` 最低（6.59%），再次印证合成研究的结论——复杂策略在真实数据下并不自动降尾部风险。
- **成本**：`delta_gamma` 因期权买卖价差（真实 ~0.94% half-spread）成本最高（80%），说明真实期权交易成本不可忽略。
- **均值-方差选择**：选 `static`（Sharpe −8.25 → −4.10，+50.4%），但 CVaR 比 delta 差——两个目标此消彼长，与合成结论一致。

## 4. 必须如实说明的边界（面试可辩护）
1. **美式 vs 欧式**：SPY 期权是**美式**，论文研究"欧式"。29d 近 ATM 美式≈欧式（提前行权溢价极小），BSM 对冲近似合理；但写报告需标注此近似。要真欧式，用 Deribit（加密，欧式，但目前被代理拦截）或 WRDS。
2. **Monte Carlo 来源**：真实只有 1 条历史路径，多路径用**平稳 bootstrap**（Politis-Romano，对真实对数收益重采样）生成，统计基于真实收益分布而非 GBM。
3. **成本模型**：标的（SPY ETF）价差取极窄（~0.006% 双边，真实流动性）；期权价差取真实近 ATM 报价。引擎已支持"标的/期权价差分离"，合成数据不受影响。
4. **修复的两个 bug**（诚实记录）：
   - V0 锚定：引擎用 `paths[0,0]` 算期权初始价值，真实历史起点是一年前（622）而非当前 spot（748）→ V0 被算成深度虚值，CTC 虚高 300x。已改为所有路径锚定当前 spot。
   - CTC 显示重复 ×100：`run_full_real.py` 把引擎已为百分比的 `ctc` 又乘 100（6.8%→679%）。已修正。

## 5. 测试
- 全量 pytest **41 项全绿**（原 37 + 新增 `test_data_real.py` 4 项，覆盖 RealMarket 的 paths/costs/surface，离线 fixture 不依赖网络）。
- `RealMarket` 既支持 `from_yfinance`（在线抓）也支持 `load(snapshot.json)`（离线分析），保证可复现、可审计。
