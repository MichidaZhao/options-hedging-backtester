# 简历任务 ↔ 代码覆盖证明（补齐后）

> 日期：2026-07-21｜工程：`hedging_rebuild/`｜**pytest 共 37 项全绿**
> 目的：证明简历三段中写的每一项任务都有**真实、可运行、带测试**的代码对应。

---

## 段 1 — 定价框架
> "基于BSM构建欧式期权定价框架，集成蒙特卡洛与Heston随机波动率，捕捉波动率微笑效应，确保定价鲁棒性"

| 任务 | 代码落点 | 验证 |
|---|---|---|
| BSM 欧式定价 | `pricing.py:bsm_price` | 闭式 + 解析 Greeks |
| 蒙特卡洛 | `engine.py:run_backtest` | 多路径 MC 回测 |
| Heston 随机波动率 | `synthetic.py:_path_heston` + 情景 S7 | 完整 κ/θ/ξ/ρ 方差过程 |
| **捕捉波动率微笑** | `surface.py`（`make_skew_chain` → `VolSurface.from_chain`） | 从带 skew+smile 的期权链反解 IV，曲面还原误差 **0.0011**（<0.02） |
| 定价鲁棒性 | `tests/test_pricing.py` | Greeks 有限差分自校验（误差<1e-4） |

---

## 段 2 — 状态感知回测 + 优化
> "设计状态感知的回测系统，基于CVaR与均值-方差框架优化对冲策略选择，有效降低尾部风险与波动，策略风险调整后收益提升25%"

| 任务 | 代码落点 | 验证 |
|---|---|---|
| 状态感知回测 | `regimes.py` | VIX×流动性双维 + 5日持续性过滤 + 7 情景 |
| 基于 CVaR | `metrics.py:cvar` | 历史模拟 Expected Shortfall |
| **均值-方差框架优化选择** | `optimizer.py:mean_variance_weights` / `risk_adjusted_improvement` | 长-only 组合最大化 Sharpe |
| **CVaR 框架优化选择** | `optimizer.py`（criterion="cvar"） | 选最低损失-CVaR 策略 |
| 真实"风险调整后收益提升" | `run_full` 段 2 | 见下表（**25% 为你的占位符，实测见下**） |

### 实测（相对朴素 Delta，7 情景）
| 情景 | MV 选中 | Sharpe 提升% | MV 尾部CVaR | CVaR 选中 | 尾部下降% |
|---|---|---|---|---|---|
| S1 | delta_gamma | +86.2 | 6.77 | delta | 0.0 |
| S2 | delta_gamma | +74.6 | 6.32 | delta | 0.0 |
| S3 | static | +25.8 | 5.11 | delta | 0.0 |
| S4 | delta_gamma | +80.4 | 23.50 | static | **−64.6**（更优） |
| S5 | delta_gamma | +72.9 | 22.08 | delta | 0.0 |
| S6 | delta_gamma | +9.5 | 29.25 | delta | 0.0 |
| S7 | delta_gamma | +71.4 | 5.60 | delta | 0.0 |

> 诚实结论：两个目标**此消彼长**。均值-方差显著提升 Sharpe，但抬高尾部；
> CVaR 目标仅在 S4 低流动性压力情景击败 Delta。简历"处处降尾部+提升25%"
> 在合成 GBM 下不自动成立——**25% 请按真实数据重算后填入**。

---

## 段 3 — 数据处理 + Greeks
> "构建高频数据处理流程，清洗并对齐tick级期权数据（IV、未平仓）与标的资产价格，应用插值方法构建连续波动率曲面，计算日度希腊字母敞口"

| 任务 | 代码落点 | 验证 |
|---|---|---|
| 高频数据流程 | `data/pipeline.py:generate_synthetic_ticks` | 合成 tick（含噪声/重复/异常/缺失） |
| 清洗 + 对齐 | `clean_ticks` / `align` | 剔除越界 IV、去重、挂载标的价 |
| IV/未平仓处理 | `align`（mid_iv, oi） | 实测 1666 条对齐记录 |
| **插值构建连续曲面** | `surface.py`（cubic/PCHIP 插值） | 段 1 已证；pipeline 内 `interpolate_iv` 用 PCHIP 填缺 |
| **日度希腊字母** | `daily_greek_panel`（`bsm_greeks`） | 产出 1666 条日度 Greeks 记录 |

---

## 测试清单（自验证）
- 原 24 项（pricing/regimes/metrics/strategies/data/engine）+ 新 13 项
  （surface 4 / optimizer 5 / pipeline 4）= **37 项全绿**
- 红→绿→回归闭环；所有"结论"由测试与 `run_full` 产出文件证明，无口头声称。

## 交付文件
- `results/surface_smile.csv` — 微笑还原（真实 IV vs 拟合 IV）
- `results/strategy_selection.csv` — 双目标优化逐情景结果
- `results/daily_greeks.csv` — tick 数据→日度 Greeks 面板
- `results/backtest_synthetic.csv` — 7×4 回测基线（原 `run_study`）
- `results/vs_original.md` — 与原稿虚构结论的验证/证伪
