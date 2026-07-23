"""Real-market study: upgrade the hedging backtest from synthetic to REAL data.

Pipeline:
  1. Load a Yahoo Finance snapshot (data/yfinance_snapshot.json).
  2. Build a genuine multi-maturity IV surface from the real option chain and
     report the smile at each maturity (proves "捕捉波动率微笑效应" on real data).
  3. Run the 4 hedging strategies over paths bootstrapped from the REAL underlying
     return distribution, priced at the REAL ATM implied vol, with REAL costs.
  4. Select the best strategy via mean-variance / CVaR (real risk-adjusted numbers).
Outputs:
  results/backtest_real.csv
  results/strategy_selection_real.csv
  results/smile_real.csv
"""
import csv
import json
import os

import numpy as np

from hedging.simulation import run_backtest
from hedging.data.market_data import RealMarket
from hedging.optimization import risk_adjusted_improvement

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAP = os.path.join(REPO_ROOT, "data", "yfinance_snapshot.json")
RESULTS = os.path.join(REPO_ROOT, "results")
N_PATHS = 120
R = 0.05
Q = 0.0
STRATEGIES = ["static", "delta", "delta_gamma", "delta_vega"]


def main():
    if not os.path.exists(SNAP):
        print(f"[!] snapshot missing: {SNAP}")
        print("    run:  python scripts/fetch_snapshot.py SPY 1y")
        return
    mkt = RealMarket.load(SNAP)
    spot = mkt.spot
    T = max(mkt.expiries[0]["expiry_days"], 1) / 365.0
    # ATM strike (closest to spot) from the first expiry's calls
    strikes = sorted({c["strike"] for c in mkt.expiries[0]["calls"] if c.get("strike")})
    K = min(strikes, key=lambda k: abs(k - spot))
    sigma = mkt.sigma
    opt = dict(K=K, T=T, r=R, q=Q, sigma=sigma, option_type="call")

    print(f"=== REAL DATA: {mkt.symbol} ===")
    print(f"  spot={spot:.2f}  hedge strike K={K:.2f}  T={T*365:.0f}d (ATM)")
    print(f"  realized history: {len(mkt.realized)} trading days")
    print(f"  ATM implied vol (used as sigma): {sigma*100:.1f}%")
    cp = mkt.cost_params()
    print(f"  real cost: half_spread={cp['half_spread']*100:.2f}%  "
          f"commission/unit={cp['commission_per_unit']}  ADV={cp['adv']:.0f}")

    # ---- 2) real IV surface + smile report -------------------------------
    surf = mkt.build_surface(R, Q)
    print(f"\n=== REAL IV SURFACE ({len(surf.maturities)} maturities x "
          f"{len(surf.strikes)} strikes) ===")
    smile_rows = []
    for Ti in surf.maturities:
        ks = np.linspace(surf.strikes.min(), surf.strikes.max(), 9)
        smile = surf.smile_curve(Ti, ks)
        smile_rows.append((Ti, ks, smile))
        mn, mx = smile.min(), smile.max()
        atm_iv = surf.iv(spot, Ti)
        print(f"  T={Ti*365:5.0f}d  ATM_IV={atm_iv*100:5.1f}%  "
              f"smile range [{mn*100:4.1f}%, {mx*100:4.1f}%]  "
              f"|skew|={(mx-mn)*100:4.1f}%")
    with open(os.path.join(RESULTS, "smile_real.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["maturity_years", "strikes", "iv_curve"])
        for Ti, ks, smile in smile_rows:
            w.writerow([f"{Ti:.4f}",
                        ";".join(f"{k:.2f}" for k in ks),
                        ";".join(f"{v:.4f}" for v in smile)])

    # ---- 3) real backtest per strategy -----------------------------------
    print(f"\n=== REAL BACKTEST ({N_PATHS} bootstrapped paths, T={T*365:.0f}d) ===")
    rows = []
    pnl_by_strategy = {}
    for st in STRATEGIES:
        res = run_backtest(mkt, opt, strategy=st, n_paths=N_PATHS,
                           return_paths=True)
        pnl_by_strategy[st] = res["pnl_paths"].flatten()
        print(f"  {st:<11} CTC={res['ctc']:6.2f}%  "
              f"CVaR95={res['cvar']:6.2f}%  Sharpe={res['sharpe']:6.3f}")
        rows.append((st, res["ctc"], res["cvar"], res["sharpe"], res["var"]))
    with open(os.path.join(RESULTS, "backtest_real.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "ctc_pct", "cvar95_pct", "sharpe", "var95_pct"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.4f}", f"{r[2]:.4f}",
                        f"{r[3]:.4f}", f"{r[4]:.4f}"])

    # ---- 4) real strategy selection --------------------------------------
    print(f"\n=== REAL STRATEGY SELECTION (vs naive Delta) ===")
    mv = risk_adjusted_improvement(pnl_by_strategy, baseline="delta",
                                   criterion="sharpe")
    cv = risk_adjusted_improvement(pnl_by_strategy, baseline="delta",
                                   criterion="cvar")
    print(f"  mean-variance: select '{mv['selected']}', "
          f"Sharpe {mv['baseline_sharpe']:.3f} -> {mv['opt_sharpe']:.3f} "
          f"({mv['improvement_pct']:+.1f}%)")
    print(f"  CVaR-min:      select '{cv['selected']}', "
          f"tail risk {cv['baseline_cvar']:.2f}% -> {cv['opt_cvar']:.2f}% "
          f"({cv['improvement_pct']:+.1f}% tail reduction)")
    with open(os.path.join(RESULTS, "strategy_selection_real.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "selected", "baseline_metric", "opt_metric",
                    "improvement_pct"])
        w.writerow(["mean_variance_sharpe", mv["selected"],
                    f"{mv['baseline_sharpe']:.4f}", f"{mv['opt_sharpe']:.4f}",
                    f"{mv['improvement_pct']:.2f}"])
        w.writerow(["cvar_tail_risk", cv["selected"],
                    f"{cv['baseline_cvar']:.4f}", f"{cv['opt_cvar']:.4f}",
                    f"{cv['improvement_pct']:.2f}"])
    print("\n[done] -> results/backtest_real.csv, smile_real.csv, "
          "strategy_selection_real.csv")


if __name__ == "__main__":
    main()
