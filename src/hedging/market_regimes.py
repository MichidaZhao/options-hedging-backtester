"""Market-state taxonomy: volatility regime (VIX) x liquidity regime.

Mirrors the paper's 2D matrix but makes every threshold explicit and testable.
"""

# Scenario calibration (synthetic baseline).
#   model: "gbm" (constant vol) | "jump" (gbm + Merton jumps) | "heston" (stochastic vol)
#   sigma: the hedger's (constant) implied vol; for heston it is sqrt(theta)
#   jump_intensity: Merton jump arrivals per year (jump model only)
#   v0/theta/kappa/xi/rho: Heston params (heston model only)
#   cost_mult: liquidity premium on top of bid-ask spread
SCENARIOS = {
    "S1": dict(vol_regime="Low",     liq_regime="High", model="gbm",   sigma=0.12, jump_intensity=0.0, vix=15, spread=0.5, volume=40000, cost_mult=1.0),
    "S2": dict(vol_regime="Med",     liq_regime="High", model="gbm",   sigma=0.20, jump_intensity=0.0, vix=25, spread=0.5, volume=40000, cost_mult=1.0),
    "S3": dict(vol_regime="High",    liq_regime="High", model="gbm",   sigma=0.35, jump_intensity=0.0, vix=38, spread=0.5, volume=40000, cost_mult=1.0),
    "S4": dict(vol_regime="Low",     liq_regime="Low",  model="gbm",   sigma=0.12, jump_intensity=0.0, vix=15, spread=3.0, volume=5000,  cost_mult=2.5),
    "S5": dict(vol_regime="Med",     liq_regime="Low",  model="gbm",   sigma=0.20, jump_intensity=0.0, vix=25, spread=3.0, volume=5000,  cost_mult=2.5),
    "S6": dict(vol_regime="Extreme", liq_regime="Low",  model="jump",  sigma=0.45, jump_intensity=2.0, vix=55, spread=3.0, volume=5000,  cost_mult=3.0),
    # Extension: stochastic-volatility regime -- where Vega hedging should actually help.
    "S7": dict(vol_regime="High",    liq_regime="High", model="heston", sigma=0.20,
               v0=0.04, theta=0.04, kappa=2.0, xi=0.4, rho=-0.7,
               vix=38, spread=0.5, volume=40000, cost_mult=1.0),
}


def classify_volatility_regime(vix):
    if vix < 20:
        return "Low"
    if vix < 30:
        return "Med"
    if vix < 45:
        return "High"
    return "Extreme"


def classify_liquidity_regime(spread_pct, volume):
    if spread_pct < 0.8 and volume > 30000:
        return "High"
    if spread_pct < 2.0 and volume > 8000:
        return "Medium"
    return "Low"


def persistent_regime(vix_series, window=5):
    """A regime is only reported once it persists >= `window` consecutive days
    (filters one-day VIX spikes). Returns list of same length (None until confirmed)."""
    series = list(vix_series)
    n = len(series)
    out = [None] * n
    i = 0
    while i < n:
        cur = classify_volatility_regime(series[i])
        j = i
        while j < n and classify_volatility_regime(series[j]) == cur:
            j += 1
        if j - i >= window:
            for k in range(i, j):
                out[k] = cur
        i = j
    return out
