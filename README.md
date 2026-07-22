# Options Hedging Strategy Backtester

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-41%20passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade Python framework for pricing European options and **backtesting
delta / gamma / vega hedging strategies** under realistic transaction costs — with a
volatility-surface builder, regime analysis, and a risk-adjusted strategy selector.

The methodology was reconstructed from scratch and validated on **real SPY option-market
data** (implied-volatility smile, multi-strategy Monte-Carlo backtest). See
[Honest scope](#honest-scope--limitations) for exactly what is original work vs. a
reconstruction.

---

## Why this exists

A prior academic draft on European-option hedging proposed a qualitative conclusion
("Delta–Vega neutral hedging is optimal in all regimes") but never implemented or
empirically tested it. This project rebuilds the full pipeline from first principles
as runnable, tested code and **stress-tests that claim against real market data**.

The headline finding: **no single hedging strategy dominates**. Under realistic costs,
plain **Delta hedging delivers the lowest tail risk (CVaR)**, while a mean–variance
selector favours a static-replication baseline for risk-adjusted return. The
"Delta–Vega always wins" claim does not survive empirical scrutiny.

## Features

- **Pricing & Greeks** — Black–Scholes–Merton analytics with closed-form Greeks (Δ, Γ,
  Vega, Θ, ρ), cross-checked by finite differences.
- **Volatility surface** — implied-volatility inversion (bisection) and a continuous
  multi-maturity surface (PCHIP interpolation) that recovers the real volatility smile.
- **Market regimes** — a 2-D taxonomy of volatility × liquidity (7 scenarios) driving
  synthetic path generation (GBM, Heston stochastic vol, Merton jump-diffusion).
- **Four hedging strategies** — Static replication (quadratic-program weight solver),
  Delta, Delta–Gamma, and Delta–Vega neutral, all with guardrails against Vega→0
  position explosion near expiry.
- **Realistic costs** — Almgren–Chriss-style trade-cost model with **separate
  underlying half-spread and option bid–ask** components.
- **Risk metrics** — VaR, CVaR (expected shortfall), and Sharpe ratio on hedging P&L.
- **Strategy selector** — mean–variance and CVaR-objective weighting to pick the
  best strategy per regime.
- **Real-data adapter** — a source-agnostic `RealMarket` interface; ships with a
  Yahoo Finance (`yfinance`) fetcher for live SPY option chains.

## Installation

```bash
git clone <your-repo-url>
cd hedging_rebuild
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Synthetic baseline (no network required)

Reproduces the full study on simulated GBM / Heston / jump paths across all 7 regimes
and writes result tables to `results/`.

```bash
python run_full.py        # single comprehensive run
python run_study.py       # parameter sweep across regimes
```

### 2. Real-market backtest (SPY)

Fetch a live SPY snapshot (1y spot history + 3 option maturities) and run the same
four strategies on real data:

```bash
python fetch_yfinance.py   # writes data/yfinance_snapshot.json  (git-ignored)
python run_full_real.py    # builds real IV surface + backtests -> results/*_real.csv
```

> Requires `yfinance` (already in `requirements.txt`). Network access to
> `query1/query2.finance.yahoo.com` is needed for the fetch step only; the backtest
> itself runs fully offline from the saved snapshot.

### 3. Tests

```bash
pytest -q     # 41 tests, ~instant, fully offline
```

## Methodology (modules)

| Module | Responsibility |
|--------|----------------|
| `hedging/pricing.py`   | BSM price + Greeks (finite-difference validated) |
| `hedging/surface.py`   | IV inversion + continuous multi-maturity surface |
| `hedging/regimes.py`   | Volatility × liquidity scenario definitions |
| `hedging/strategies.py`| Static / Δ / ΔΓ / Δν hedge solvers |
| `hedging/costs.py`     | Almgren–Chriss trade-cost (underlying + option spread) |
| `hedging/metrics.py`   | VaR / CVaR / Sharpe on hedging P&L |
| `hedging/engine.py`    | Monte-Carlo backtest loop (strategy-agnostic) |
| `hedging/optimizer.py` | Mean–variance & CVaR strategy selection |
| `hedging/data/`        | Synthetic generators + real-market adapter (`RealMarket`) |

The backtest is **strategy-agnostic**: the engine consumes a market object that exposes
`paths()`, `cost_params()`, and `build_surface()`, so synthetic and real data flow
through the identical code path.

## Key results

All figures below are produced by the code in this repo and are reproducible.

- **Real IV surface (SPY, ~29d to expiry, 120 bootstrap paths):** captures the genuine
  volatility smile — implied vols ranging **11%–69%** with a downside skew of
  **40–58%**. See `results/smile_real.csv`.
- **Tail risk:** **Delta hedging has the lowest CVaR (≈6.6%)**; Delta–Gamma is the most
  expensive because of option bid–ask frictions (cost contribution up to ≈80%).
- **Risk-adjusted selection:** a mean–variance selector picks the **static-replication**
  baseline, improving Sharpe by **≈+50%** on the real snapshot; the same selector on
  synthetic data shows improvements in the **+9% to +86%** range depending on regime.
- **Debunk:** the original draft's claim that Delta–Vega neutral is optimal *in all
  scenarios* is **rejected** — no strategy dominates; the right choice is regime- and
  objective-dependent.详见 `results/vs_original.md`.

Full tables: `results/backtest_real.csv`, `results/strategy_selection_real.csv`,
`results/backtest_synthetic.csv`. Resume-coverage mapping: `results/COVERAGE.md`.

## Project structure

```
hedging_rebuild/
├── src/hedging/          # library (pricing, surface, strategies, engine, ...)
│   └── data/             # synthetic generators + RealMarket adapter
├── tests/                # 41 pytest cases (offline)
├── results/              # generated reports & CSVs (committed as evidence)
├── fetch_yfinance.py     # live SPY snapshot fetcher
├── run_full.py           # synthetic baseline
├── run_full_real.py      # real-data backtest
├── run_study.py          # regime sweep
├── config.yaml           # scenario / engine parameters
├── requirements.txt
└── README.md
```

## Testing

The suite (`pytest -q`) covers pricing/Greeks accuracy, IV-surface recovery
(reconstruction error ≈ 0.0011), regime classification, all four strategies, the
cost model, risk metrics, the engine, the optimizer, and the real-data adapter via an
**offline fixture** (no network needed). 41 tests, all passing.

## Honest scope & limitations

This repository is an **independent, from-scratch reconstruction** of a hedging-study
methodology. It does not redistribute or claim the results of any prior unpublished
draft; all numerical results here are generated by the code in this repo.

Known limitations (stated plainly so results are not over-read):

- **American vs European:** the live snapshot uses **SPY options, which are American**.
  For near-ATM, short-dated contracts the early-exercise premium is negligible, so the
  European-model approximation is reasonable — but it is an approximation. A true
  European book (e.g. index options or crypto options via Deribit) would remove this
  caveat; a `deribit.py` adapter stub is included.
- **Single snapshot:** the real-data conclusion comes from one SPY snapshot expanded by
  stationary bootstrap, not a multi-year historical study. Treat the real-data numbers
  as illustrative, not as a settled empirical law.
- **Cost model:** transaction costs use a parsimonious Almgren–Chriss half-spread /
  ADV specification, not a full market-impact calibration.

## License

MIT — see [LICENSE](LICENSE).
