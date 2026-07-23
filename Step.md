# Options Hedging Backtester

A from-scratch, production-grade Python framework for **comparing option
hedging strategies** under realistic market conditions — built as an independent
reconstruction of a conceptual academic study on European-option hedging, then
validated against **real market data**.

> **Positioning (read this first).** The original study was a *conceptual* draft:
> its empirical claims were never computed. This repository is the implementation
> that should have backed it — every number below is produced by code in this repo
> and verified by the test suite, not asserted.

## What it does

- **Pricing & Greeks** — Black–Scholes–Merton with analytic Greeks (cross-checked
  by finite differences in the tests).
- **Market regimes** — seven engineered scenarios spanning volatility level/regime
  and liquidity stress (calm / stressed / crisis / gappy / Heston stochastic vol).
- **Four hedging strategies** — static replication (least-squares), Delta,
  Delta–Gamma, and Delta–Vega neutral.
- **Volatility surface** — implied-vol inversion + continuous multi-maturity
  surface (PCHIP), with measured smile-recovery error.
- **Realistic costs** — Almgren–Chriss-style spread + ADV + commission, separated
  for the underlying and the option leg.
- **Risk metrics** — CVaR / VaR / Sharpe, with a mean-variance / CVaR strategy
  selector.
- **Real-data bridge** — Yahoo Finance snapshot → source-agnostic `Market`
  interface, so swapping in Deribit / WRDS never touches the engine.

## Repository structure

```
options-hedging-backtester/
├── README.md
├── LICENSE
├── pyproject.toml            # pytest config + installable package metadata
├── requirements.txt
├── config.yaml               # study parameters (option, seeds, paths)
├── src/hedging/              # the library
│   ├── pricing.py            # BSM price + analytic Greeks
│   ├── simulation.py         # Monte-Carlo backtest engine
│   ├── strategies.py         # static / delta / delta-gamma / delta-vega
│   ├── transaction_costs.py  # Almgren-Chriss cost model
│   ├── risk_metrics.py       # CVaR / VaR / Sharpe
│   ├── market_regimes.py     # 7 scenario definitions
│   ├── volatility_surface.py # IV inversion + continuous surface
│   ├── optimization.py       # mean-variance / CVaR selection
│   └── data/
│       ├── market_sim.py     # synthetic GBM / jump / Heston paths (default)
│       ├── market_data.py    # real-snapshot bridge (RealMarket)
│       ├── pipeline.py       # tick -> daily Greek panel
│       ├── ingest.py         # Yahoo Finance fetcher
│       ├── deribit.py        # (optional) Deribit adapter stub
│       └── yfinance_src.py   # (optional) urllib-based adapter
├── scripts/                  # runnable studies (run from repo root)
│   ├── backtest_synthetic.py # 6-scenario x 4-strategy table
│   ├── sweep_regimes.py      # per-resume-bullet coverage run
│   ├── backtest_real.py      # real-data backtest + strategy selection
│   └── fetch_snapshot.py     # download a Yahoo Finance snapshot
├── tests/                    # 41 tests (red-green-regression)
├── docs/
│   └── methodology.md        # real-data pipeline, findings, caveats
├── results/                  # generated CSV artifacts (committed examples)
└── data/                     # local snapshots (git-ignored)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, to make `hedging` importable without PYTHONPATH:
pip install -e .
```

## Usage

All scripts are run from the **repository root** (they read `config.yaml` and
write under `results/` relative to the current directory).

```bash
# Synthetic baseline (default, no network)
python scripts/backtest_synthetic.py     # 6x4 results table  -> results/backtest_synthetic.csv
python scripts/sweep_regimes.py          # per-bullet coverage -> results/*.csv

# Real data
python scripts/fetch_snapshot.py SPY 1y  # writes data/yfinance_snapshot.json (git-ignored)
python scripts/backtest_real.py          # real IV surface + 4-strategy backtest -> results/*_real.csv
```

See [`docs/methodology.md`](docs/methodology.md) for the full real-data pipeline
and the exact figures.

## Key findings (real-data run, SPY)

- **Volatility smile is captured from live quotes** — per-maturity IV spans
  roughly **11%–69%** across strikes.
- **Delta hedging has the lowest tail risk** — smallest CVaR (≈ 6.59% at 95%) on
  the real snapshot. The claim that "delta–vega is optimal in every regime" is
  **not** supported by the data.
- **Risk-adjusted return** — the static-replication strategy shows the best Sharpe
  on the real sample (≈ **+50.4%** vs. the delta baseline). The synthetic study
  reports a wider mean-variance improvement band (+9.5% to +86.2%) across the seven
  engineered regimes.

## Honest limitations

- **Option type.** SPY options are *American*; the thesis studies *European*.
  Near-ATM, short-dated early-exercise premium is negligible, so BSM is a fine
  approximation — but it is flagged, not hidden. For genuinely European underlyings
  (Deribit / WRDS), swap only the data source; the engine is unchanged.
- **Single snapshot.** One symbol, one 1y window. Illustrative, not a panel study.
- **Cost model** is a realistic Almgren–Chriss approximation, not a broker tape.
- Synthetic runs are seeded/deterministic; real runs depend on the fetch date.

## Testing

```bash
pip install pytest
pytest                 # 41 tests, all green
```

Every quantitative claim above is backed by a test or a generated `results/*.csv`.

## License

MIT — see [LICENSE](LICENSE).
