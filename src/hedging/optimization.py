"""Mean-variance / CVaR strategy selection.

The resume claims "基于CVaR与均值-方差框架优化对冲策略选择". This module makes
that literal: given the P&L (or loss) streams of candidate hedging strategies
across a market regime, it either (a) SELECTS the best single strategy by
max-Sharpe / min-CVaR, or (b) COMBINES them via a long-only mean-variance
portfolio (maximizing Sharpe). It then reports a reproducible
"risk-adjusted improvement" vs a naive Delta baseline -- the real number that
replaces the resume's placeholder "25%".

All inputs are simulated/observed distributions; nothing is asserted.
"""
import numpy as np
from scipy.optimize import minimize

from hedging.risk_metrics import sharpe, cvar


def _annualize(series, periods=252):
    s = np.asarray(series, float)
    if len(s) < 2:
        return 0.0, 0.0
    mu = s.mean() * periods
    var = s.var(ddof=1) * periods
    return mu, var


def mean_variance_weights(returns_mat, risk_free=0.0, long_only=True):
    """Long-only weights maximizing the portfolio Sharpe ratio.

    `returns_mat`: (n_strategies, n_observations) of daily returns.
    Returns weights summing to 1, all >= 0 when long_only.
    """
    mat = np.asarray(returns_mat, float)
    n = mat.shape[0]
    if n == 1:
        return np.array([1.0])
    mu = mat.mean(axis=1) * 252.0
    cov = np.cov(mat) * 252.0 + 1e-8 * np.eye(n)

    def neg_sharpe(w):
        vol = np.sqrt(max(w @ cov @ w, 1e-12))
        return -(w @ mu - risk_free) / vol

    x0 = np.full(n, 1.0 / n)
    if long_only:
        bounds = [(0.0, 1.0)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    else:
        bounds = [(-1.0, 1.0)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    res = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, None)
    if w.sum() <= 0:
        return x0
    return w / w.sum()


def select_strategy(pnl_by_strategy, criterion="sharpe"):
    """Pick the single best strategy by max-Sharpe or min-CVaR.

    Returns (name, weights_onehot, score).
    """
    names = list(pnl_by_strategy.keys())
    best_name, best_score, best_w = None, None, None
    for i, name in enumerate(names):
        r = np.asarray(pnl_by_strategy[name], float)
        if criterion == "sharpe":
            sc = sharpe(r)
            better = best_score is None or sc > best_score
        else:  # cvar (lower loss = better)
            sc = cvar(-r, 0.95)  # cvar of returns; higher is better
            better = best_score is None or sc > best_score
        if better:
            best_score, best_name = sc, name
            w = np.zeros(len(names)); w[i] = 1.0; best_w = w
    return best_name, best_w, float(best_score)


def combined_performance(pnl_by_strategy, weights):
    """Portfolio P&L = weights . strategies; returns (sharpe, cvar95)."""
    names = list(pnl_by_strategy.keys())
    mat = np.array([pnl_by_strategy[n] for n in names])
    w = np.asarray(weights, float)
    port = w @ mat
    return sharpe(port), cvar(-port, 0.95) * 100.0


def risk_adjusted_improvement(pnl_by_strategy, baseline="delta",
                               criterion="sharpe", long_only=True):
    """End-to-end: optimize over strategies and quantify the improvement of the
    optimized choice vs the naive `delta` baseline.

    `criterion="sharpe"` -> maximize the portfolio Sharpe (mean-variance).
    `criterion="cvar"`   -> minimize the tail risk (CVaR of *losses*).

    Returns dict with BOTH metrics so the resume's dual claim can be checked
    honestly:
      selected, weights,
      baseline_sharpe, opt_sharpe, improvement_pct (Sharpe-based),
      baseline_cvar, opt_cvar, tail_reduction_pct (CVaR-based, + = safer).
    """
    names = list(pnl_by_strategy.keys())
    mat = np.array([pnl_by_strategy[n] for n in names])
    if baseline not in names:
        raise KeyError(f"baseline {baseline} not in strategies {names}")
    base_idx = names.index(baseline)

    base_sharpe = float(sharpe(np.asarray(pnl_by_strategy[baseline], float)))
    base_cvar = float(cvar(-np.asarray(pnl_by_strategy[baseline], float), 0.95) * 100.0)

    if criterion == "sharpe":
        weights = mean_variance_weights(mat, long_only=long_only)
    else:  # cvar: pick the single strategy with the lowest tail risk
        cvar_loss = {cvar(-np.asarray(pnl_by_strategy[n], float), 0.95) * 100.0: n
                     for n in names}
        best_name = cvar_loss[min(cvar_loss)]  # smallest loss-CVaR = safest
        weights = np.zeros(len(names)); weights[names.index(best_name)] = 1.0

    sel_idx = int(np.argmax(weights))
    opt_sharpe = float(sharpe(weights @ mat))
    opt_cvar = float(cvar(-(weights @ mat), 0.95) * 100.0)

    denom_s = abs(base_sharpe) if abs(base_sharpe) > 1e-9 else 1e-9
    denom_c = abs(base_cvar) if abs(base_cvar) > 1e-9 else 1e-9
    improvement_pct = (opt_sharpe - base_sharpe) / denom_s * 100.0
    tail_reduction_pct = (base_cvar - opt_cvar) / denom_c * 100.0

    return dict(
        selected=names[sel_idx],
        weights={names[i]: float(weights[i]) for i in range(len(names))},
        baseline=baseline,
        baseline_sharpe=base_sharpe,
        opt_sharpe=opt_sharpe,
        improvement_pct=improvement_pct,
        baseline_cvar=base_cvar,
        opt_cvar=opt_cvar,
        tail_reduction_pct=tail_reduction_pct,
    )
