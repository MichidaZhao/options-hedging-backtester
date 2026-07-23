"""Implied-volatility surface: calibration + interpolation.

Captures the volatility smile/skew across strikes and maturities and builds a
continuous surface queryable at any (strike, maturity). This is the piece the
resume calls "捕捉波动率微笑效应" / "应用插值方法构建连续波动率曲面".

- `implied_vol`: recover BSM IV from a market price (bisection, robust).
- `VolSurface`: carries an IV grid (maturities x strikes), fits a cubic spline
  in log-moneyness per maturity, then interpolates across maturities, so
  `surface.iv(K, T)` is continuous in both dimensions.
- `make_skew_chain`: synthetic option chain whose true IV follows a skew+smile,
  used to prove the surface actually *recovers* the smile.
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline, interp1d

from hedging.pricing import bsm_price


def implied_vol(price, S, K, T, r, q, option_type="call", tol=1e-10, max_iter=200):
    """Recover the BSM implied vol (total, not %) from a market price.

    Returns NaN if the price is outside the no-arbitrage intrinsic bound.
    """
    if T <= 0 or price <= 0:
        return float("nan")
    lower = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    if price <= lower:
        return float("nan")
    lo, hi = 1e-4, 5.0
    # widen hi if needed so the target price is bracketed
    if bsm_price(S, K, T, r, q, hi, option_type) < price:
        hi = 10.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if bsm_price(S, K, T, r, q, mid, option_type) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def make_skew_chain(S, r, q, strikes, maturities, base=0.20, skew=-0.10,
                    smile=0.06, term_slope=0.15, seed=0):
    """Synthetic option chain whose TRUE iv(k, T) = base + skew*k + smile*k^2
    + term_slope*log(T), with k = log(K/S). Produces a realistic equity-style
    skew+smile and a term-structure tilt. Returns (chain, true_iv_grid)."""
    rng = np.random.default_rng(seed)
    strikes = np.asarray(strikes, float)
    maturities = np.asarray(maturities, float)
    k = np.log(strikes / S)
    chain = []
    true_grid = np.zeros((len(maturities), len(strikes)))
    for i, T in enumerate(maturities):
        for j, K in enumerate(strikes):
            iv = base + skew * k[j] + smile * k[j] ** 2 + term_slope * math.log(T)
            iv = max(iv, 0.02)
            true_grid[i, j] = iv
            # perturb the market price slightly so calibration is non-trivial
            px = bsm_price(S, K, T, r, q, iv * (1 + rng.normal(0, 0.005)), "call")
            chain.append(dict(K=float(K), T=float(T), price=float(px),
                              option_type="call", maturity_idx=i, strike_idx=j))
    return chain, true_grid


class VolSurface:
    """Continuous IV surface over (strike, maturity)."""

    def __init__(self, S, r, q, strikes, maturities, iv_grid):
        self.S = float(S)
        self.r = float(r)
        self.q = float(q)
        self.strikes = np.asarray(strikes, float)
        self.maturities = np.asarray(maturities, float)
        self.log_money = np.log(self.strikes / self.S)
        self.iv_grid = np.asarray(iv_grid, float)
        self._splines = []
        for i in range(len(self.maturities)):
            iv = self.iv_grid[i]
            mask = np.isfinite(iv) & (iv > 0)
            if mask.sum() >= 4:
                self._splines.append(CubicSpline(self.log_money[mask], iv[mask]))
            elif mask.sum() >= 2:
                self._splines.append(interp1d(self.log_money[mask], iv[mask],
                                              kind="linear", fill_value="extrapolate"))
            else:
                const = float(iv[mask][0]) if mask.sum() else 0.2
                self._splines.append(lambda k, c=const: c)

    @classmethod
    def from_chain(cls, S, r, q, chain):
        """Build a surface from a list of option quotes {K, T, price, type}.
        Grid is inferred from the unique strikes/maturities present."""
        strikes = np.array(sorted({c["K"] for c in chain}), float)
        mats = np.array(sorted({c["T"] for c in chain}), float)
        grid = np.full((len(mats), len(strikes)), np.nan)
        smap = {s: j for j, s in enumerate(strikes)}
        tmap = {t: i for i, t in enumerate(mats)}
        for c in chain:
            iv = implied_vol(c["price"], S, c["K"], c["T"], r, q,
                             c.get("option_type", "call"))
            grid[tmap[c["T"]], smap[c["K"]]] = iv
        return cls(S, r, q, strikes, mats, grid)

    @classmethod
    def from_iv_grid(cls, S, r, q, strikes, maturities, iv_grid):
        """Build a surface directly from an IV grid (rows=maturities,
        cols=strikes). Used when market quotes already provide mark_iv
        (e.g. Deribit), so no price->IV inversion is needed."""
        return cls(S, r, q, strikes, maturities, iv_grid)

    def iv(self, K, T):
        """Implied vol at arbitrary strike/maturity (continuous in both)."""
        k = math.log(float(K) / self.S)
        iv_at_T = np.array([float(sp(k)) for sp in self._splines])
        iv_at_T = np.clip(iv_at_T, 1e-3, 10.0)
        if len(self.maturities) == 1:
            return float(iv_at_T[0])
        order = np.argsort(self.maturities)
        Ts = self.maturities[order]
        ivs = iv_at_T[order]
        if T <= Ts[0]:
            return float(ivs[0])
        if T >= Ts[-1]:
            return float(ivs[-1])
        sp_t = interp1d(Ts, ivs, kind="linear", fill_value="extrapolate")
        return float(sp_t(T))

    def smile_curve(self, T, strikes):
        """IV as a function of strike at a fixed maturity -- the 'smile'."""
        return np.array([self.iv(K, T) for K in strikes])
