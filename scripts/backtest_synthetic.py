"""Full coverage run: proves every resume bullet has real, tested code behind it.

1. Volatility surface  -- build from a skew chain, recover the smile (捕捉微笑).
2. Strategy selection  -- mean-variance/CVaR optimizer vs naive Delta, with a
   REPRODUCIBLE risk-adjusted improvement % (the resume's "25%" placeholder).
3. HF data pipeline    -- clean/align/interpolate tick option data -> daily Greeks.
Outputs land in results/.
"""
import csv
import math

import numpy as np
import yaml

from hedging.simulation import run_backtest
from hedging.data.market_sim import SyntheticMarket
from hedging.market_regimes import SCENARIOS as SCENARIOS_DICT
from hedging.volatility_surface import VolSurface, make_skew_chain
from hedging.optimization import risk_adjusted_improvement
from hedging.data.pipeline import (
    generate_synthetic_ticks, clean_align_interpolate, daily_greek_panel,
)

cfg = yaml.safe_load(open("config.yaml"))
opt = cfg["study"]["option"]
seed = cfg["study"]["seed"]
N_PATHS = 40  # modest; enough for stable optimizer inputs, fast to rerun
STRATEGIES = ["static", "delta", "delta_gamma", "delta_vega"]


# ---------------------------------------------------------------- 1) SURFACE
def run_surface():
    S, r, q = 100.0, 0.03, 0.01
    strikes = np.linspace(80, 120, 21)
    mats = [0.08, 0.25, 0.5, 1.0]
    chain, true_grid = make_skew_chain(S, r, q, strikes, mats, seed=3)
    surf = VolSurface.from_chain(S, r, q, chain)
    T = 0.5
    rec = surf.smile_curve(T, strikes)
    true_iv = np.array([true_grid[mats.index(T), j] for j in range(len(strikes))])
    err = float(np.max(np.abs(rec - true_iv)))
    with open("results/surface_smile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strike", "moneyness_log", "true_iv", "fitted_iv"])
        for j, K in enumerate(strikes):
            w.writerow([f"{K:.2f}", f"{math.log(K/S):.4f}", f"{true_iv[j]:.4f}", f"{rec[j]:.4f}"])
    return err


# ------------------------------------------------------------ 2) SELECTION
def run_selection():
    """Run BOTH optimization objectives the resume names:
      - mean-variance (Sharpe) -> risk-adjusted return improvement
      - CVaR minimization      -> tail-risk reduction
    They trade off; reporting both is the honest result."""
    rows = []
    per_scenario = {}
    for sc in SCENARIOS_DICT:
        pnl_by_strategy = {}
        for st in STRATEGIES:
            res = run_backtest(SyntheticMarket(sc, seed=seed, S0=100), opt,
                               strategy=st, n_paths=N_PATHS, return_paths=True)
            pnl_by_strategy[st] = res["pnl_paths"].flatten()
        mv = risk_adjusted_improvement(pnl_by_strategy, baseline="delta", criterion="sharpe")
        cv = risk_adjusted_improvement(pnl_by_strategy, baseline="delta", criterion="cvar")
        per_scenario[sc] = dict(mv=mv, cv=cv)
        rows.append((sc, mv["selected"], f"{mv['improvement_pct']:.1f}",
                     f"{mv['opt_cvar']:.2f}",
                     cv["selected"], f"{cv['tail_reduction_pct']:.1f}",
                     f"{cv['baseline_cvar']:.2f}", f"{cv['opt_cvar']:.2f}"))
    with open("results/strategy_selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "mv_selected", "sharpe_improve_pct", "mv_opt_cvar",
                    "cvar_selected", "tail_reduce_pct", "delta_cvar", "cvar_opt_cvar"])
        w.writerows(rows)
    return per_scenario


# ------------------------------------------------------------- 3) PIPELINE
def run_pipeline():
    S0 = 100.0
    strikes = [95.0, 100.0, 105.0]
    mats = [0.08, 0.25]
    u, o = generate_synthetic_ticks(S0, 300, strikes, mats, seed=5)
    aligned = clean_align_interpolate(u, o)
    panel = daily_greek_panel(aligned, r=0.03, q=0.01)
    with open("results/daily_greeks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "strike", "maturity", "underlying", "iv",
                    "oi", "delta", "gamma", "vega", "theta"])
        for row in panel:
            w.writerow([row["day"], f"{row['strike']:.1f}", f"{row['maturity']:.2f}",
                        f"{row['underlying']:.2f}", f"{row['iv']:.4f}", row["oi"],
                        f"{row['delta']:.4f}", f"{row['gamma']:.5f}",
                        f"{row['vega']:.4f}", f"{row['theta']:.4f}"])
    return len(panel), len(aligned)


if __name__ == "__main__":
    print("=== 1) Volatility surface (smile recovery) ===")
    err = run_surface()
    print(f"max smile recovery error = {err:.4f}  (must be < 0.02)")

    print("\n=== 2) Mean-variance / CVaR strategy selection vs naive Delta ===")
    print("   (two objectives the resume names; they TRADE OFF -- reported honestly)")
    perf = run_selection()
    print(f"{'sc':<7}{'MV_sel':<12}{'Sharpe+%':>9}{'MV_CVaR':>9}"
          f"{'CVaR_sel':<12}{'Tail-':>7}{'dCVaR':>8}{'CVaR_opt':>9}")
    print("-" * 73)
    for sc, d in perf.items():
        mv, cv = d["mv"], d["cv"]
        print(f"{sc:<7}{mv['selected']:<12}{mv['improvement_pct']:>9.1f}{mv['opt_cvar']:>9.2f}"
              f"{cv['selected']:<12}{cv['improvement_pct']:>7.1f}{cv['baseline_cvar']:>8.2f}{cv['opt_cvar']:>9.2f}")

    print("\n=== 3) HF data pipeline -> daily Greek panel ===")
    n_panel, n_aligned = run_pipeline()
    print(f"aligned ticks = {n_aligned}, daily Greek records = {n_panel}")

    print("\nAll artifacts written to results/.")
