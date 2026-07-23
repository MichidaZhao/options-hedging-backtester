"""Synthetic market generator (default, network-free, reproducible baseline).

Paths follow GBM; the Extreme scenario adds Merton jumps. The hedger prices
with a *constant* implied vol (the stated IV), so when the true path is
stochastic/jumpy the hedge error is realistic -- exactly the effect the paper
claims but never computed.
"""
import math
import numpy as np

from hedging.market_regimes import SCENARIOS


def generate_path(scenario, n_days, seed, S0=100.0, r=0.05, q=0.0):
    cfg = SCENARIOS[scenario]
    model = cfg.get("model", "gbm")
    if model == "heston":
        return _path_heston(cfg, n_days, seed, S0, r, q)
    sigma = cfg["sigma"]
    lam = cfg.get("jump_intensity", 0.0)
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    path = np.empty(n_days + 1)
    path[0] = S0
    for t in range(1, n_days + 1):
        z = rng.normal()
        S = path[t - 1] * math.exp((r - q - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z)
        if lam > 0 and rng.random() < lam * dt:
            # Merton jump: lognormal surprise
            S *= math.exp(rng.normal(-0.05, 0.20))
        path[t] = S
    return path


def _path_heston(cfg, n_days, seed, S0, r, q):
    """Heston stochastic-volatility path. The hedger still prices with constant
    IV = sqrt(theta), so genuine volatility risk remains unhedged by Delta alone."""
    v0 = cfg.get("v0", 0.04)
    theta = cfg.get("theta", 0.04)
    kappa = cfg.get("kappa", 2.0)
    xi = cfg.get("xi", 0.4)
    rho = cfg.get("rho", -0.7)
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    S = np.empty(n_days + 1)
    v = np.empty(n_days + 1)
    S[0], v[0] = S0, v0
    for t in range(1, n_days + 1):
        z1, z2 = rng.normal(), rng.normal()
        dW1 = math.sqrt(dt) * z1
        dW2 = math.sqrt(dt) * (rho * z1 + math.sqrt(1 - rho * rho) * z2)
        v[t] = max(v[t - 1] + kappa * (theta - v[t - 1]) * dt + xi * math.sqrt(max(v[t - 1], 0.0)) * dW2, 1e-6)
        S[t] = S[t - 1] * math.exp((r - q - 0.5 * v[t - 1]) * dt + math.sqrt(v[t - 1]) * dW1)
    return S


class SyntheticMarket:
    """Market interface consumed by the engine. Swap for a real adapter later."""

    def __init__(self, scenario, seed=0, S0=100.0, r=0.05, q=0.0):
        self.scenario = scenario
        self.seed = seed
        self.S0 = S0
        self.r = r
        self.q = q
        self.cfg = SCENARIOS[scenario]

    def paths(self, n_paths, n_days):
        return np.array([
            generate_path(self.scenario, n_days, self.seed + i, self.S0, self.r, self.q)
            for i in range(n_paths)
        ])

    def cost_params(self):
        spread_frac = self.cfg["spread"] / 100.0       # bid-ask spread as fraction
        half = (spread_frac / 2.0) * self.cfg.get("cost_mult", 1.0)
        return dict(half_spread=half, adv=self.cfg["volume"], commission_per_unit=0.5)
