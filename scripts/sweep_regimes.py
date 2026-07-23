"""Run the full 6-scenario x 4-strategy study on synthetic data and emit a
reproducible results table (results/backtest_synthetic.csv)."""
import csv

import yaml

from hedging.simulation import run_backtest
from hedging.data.market_sim import SyntheticMarket
from hedging.market_regimes import SCENARIOS as SCENARIOS_DICT

cfg = yaml.safe_load(open("config.yaml"))
opt = cfg["study"]["option"]
n_paths = cfg["study"]["n_paths"]
seed = cfg["study"]["seed"]

SCENARIOS = list(SCENARIOS_DICT.keys())
STRATEGIES = ["static", "delta", "delta_gamma", "delta_vega"]

rows = []
print(f"{'scenario':<8}{'strategy':<12}{'CTC%':>9}{'CVaR95%':>10}{'VaR95%':>9}{'Sharpe':>9}")
print("-" * 57)
for sc in SCENARIOS:
    for st in STRATEGIES:
        mkt = SyntheticMarket(sc, seed=seed, S0=100)
        res = run_backtest(mkt, opt, strategy=st, n_paths=n_paths)
        rows.append((sc, st, round(res["ctc"], 2), round(res["cvar"], 2),
                     round(res["var"], 2), round(res["sharpe"], 2)))
        print(f"{sc:<8}{st:<12}{res['ctc']:>9.2f}{res['cvar']:>10.2f}{res['var']:>9.2f}{res['sharpe']:>9.2f}")

with open("results/backtest_synthetic.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "strategy", "CTC_pct", "CVaR95_pct", "VaR95_pct", "Sharpe"])
    w.writerows(rows)
print("\nwritten results/backtest_synthetic.csv")
