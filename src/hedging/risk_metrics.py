"""Risk metrics: VaR, CVaR (Expected Shortfall), Sharpe. Historical-simulation."""
import math
import numpy as np


def var(losses, alpha=0.95):
    """Historical VaR at confidence `alpha` (a loss value, positive = bad)."""
    x = np.sort(np.asarray(losses, dtype=float))
    n = len(x)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(alpha * n)))
    k = min(k, n)
    return float(x[k - 1])


def cvar(losses, alpha=0.95):
    """CVaR = mean of losses exceeding VaR. Always >= VaR (coherent)."""
    x = np.sort(np.asarray(losses, dtype=float))
    n = len(x)
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(alpha * n)))
    k = min(k, n)
    tail = x[k - 1:]
    return float(np.mean(tail))


def sharpe(returns, rf=0.0, periods=252):
    """Annualized Sharpe of a return stream; 0 when std is 0."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    std = r.std(ddof=1)
    if std == 0:
        return 0.0
    return float((r.mean() - rf) / std * math.sqrt(periods))
