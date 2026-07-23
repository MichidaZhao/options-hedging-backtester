"""Bridge REAL market data (Yahoo Finance snapshot) into the backtest engine.

The engine only needs two things from a `Market`:
  - `market.paths(n_paths, n_days)`  -> realized price paths (n_paths x n_days+1)
  - `market.cost_params()`          -> transaction-cost parameters

`RealMarket` implements both from a saved `yfinance_snapshot.json`:
  - the *underlying* history is the empirical return distribution; for Monte
    Carlo we generate multiple paths via a stationary bootstrap (Politis-Romano)
    of the real log-returns, so statistics are grounded in actual market data
    rather than a synthetic GBM.
  - implied vols come straight from the real option chain (no inversion needed),
    and `build_surface()` builds a genuine multi-maturity IV surface.
  - costs are derived from the real bid/ask spread of near-ATM options and the
    underlying's average daily volume.

This is what upgrades the study from "synthetic baseline" to "real market data".
"""
import json
import math
import os

import numpy as np

from hedging.volatility_surface import VolSurface


class RealMarket:
    def __init__(self, snapshot):
        self.snap = snapshot
        self.symbol = snapshot.get("symbol", "UNK")
        self.spot = float(snapshot["spot"])
        self.underlying = snapshot["underlying"]
        self.expiries = snapshot.get("expiries") or [{
            "expiry": snapshot.get("expiry"),
            "expiry_days": snapshot.get("expiry_days"),
            "calls": snapshot.get("calls", []),
            "puts": snapshot.get("puts", []),
        }]
        self.realized = np.array([u["close"] for u in self.underlying], float)
        vols = [u.get("volume", 0) for u in self.underlying if u.get("volume")]
        self.adv = float(np.mean(vols)) if vols else 1e8
        self._atm_iv = self._compute_atm_iv()

    # ---- construction ----------------------------------------------------
    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    @classmethod
    def from_yfinance(cls, symbol="SPY", period="1y", expiry_indices=None):
        """Fetch live, save, and load. Requires network + yfinance."""
        from hedging.data.ingest import fetch
        snap = fetch(symbol, period, expiry_indices)
        return cls(snap)

    # ---- helpers ---------------------------------------------------------
    def _compute_atm_iv(self):
        e0 = self.expiries[0]
        cs = [c for c in e0["calls"]
              if c.get("impliedVolatility") and c.get("strike")]
        if not cs:
            return 0.20
        cs.sort(key=lambda c: abs(c["strike"] - self.spot))
        near = [c for c in cs if abs(c["strike"] - self.spot) / self.spot < 0.02]
        pool = near or cs[:5]
        return float(np.mean([c["impliedVolatility"] for c in pool]))

    @property
    def sigma(self):
        """ATM implied vol -- use as the engine's `sigma` for real-data runs."""
        return self._atm_iv

    # ---- Market interface (engine consumes these) ------------------------
    def paths(self, n_paths=50, n_days=None, seed=0):
        """Return price paths, all anchored at the CURRENT spot.

        n_paths==1 -> the most recent realized window (ends at today's spot), so
                     the option (priced at spot) and the path start are consistent.
        n_paths>1  -> stationary bootstrap of the real log-return distribution,
                     starting from today's spot (not the year-ago history start).
        """
        if n_days is None:
            n_days = len(self.realized) - 1
        if n_paths <= 1:
            window = self.realized[-(n_days + 1):] if len(self.realized) >= n_days + 1 \
                else self.realized
            return window.reshape(1, -1)

        rets = np.diff(np.log(self.realized))
        n = len(rets)
        if n == 0:
            raise ValueError("underlying history too short for bootstrap")
        p = 1.0 / math.sqrt(n)  # mean block length ~ sqrt(n)
        rng = np.random.default_rng(seed)
        paths = np.empty((n_paths, n_days + 1))
        paths[:, 0] = self.spot
        for b in range(n_paths):
            logret = []
            while len(logret) < n_days:
                start = int(rng.integers(n))
                L = int(rng.geometric(p))  # geometric block length
                logret.extend(rets[start: start + L])
            logret = logret[:n_days]
            full = np.concatenate([[0.0], np.cumsum(logret)])
            paths[b] = self.spot * np.exp(full)
        return paths

    def cost_params(self):
        cs = [c for c in self.expiries[0]["calls"]
              if c.get("bid") and c.get("ask") and c.get("strike")]
        if not cs:
            return dict(half_spread=0.005, adv=self.adv, commission_per_unit=0.5)
        cs.sort(key=lambda c: abs(c["strike"] - self.spot))
        spreads = []
        for c in cs[:20]:
            mid = 0.5 * (c["bid"] + c["ask"])
            if mid > 0 and c["ask"] >= c["bid"]:
                spreads.append((c["ask"] - c["bid"]) / mid)
        opt_spread = float(np.mean(spreads)) if spreads else 0.01
        # SPY is an ultra-liquid ETF: underlying round-trip spread is a few bps.
        und_spread = 0.00003
        return dict(half_spread=und_spread, adv=self.adv,
                    commission_per_unit=0.5,
                    half_spread_underlying=und_spread,
                    half_spread_option=opt_spread / 2.0)

    # ---- IV surface (real) ----------------------------------------------
    def build_surface(self, r=0.05, q=0.0):
        rows = []
        lo_k, hi_k = 0.7 * self.spot, 1.3 * self.spot  # drop far wings (stale quotes)
        for e in self.expiries:
            T = max(e.get("expiry_days", 30), 1) / 365.0
            for c in e["calls"]:
                iv = c.get("impliedVolatility")
                K = c.get("strike")
                oi = c.get("openInterest")
                if not iv or not K:
                    continue
                # clean tick data: sane IV band, real strike, non-trivial liquidity
                if not (0.03 <= iv <= 0.8):
                    continue
                if not (lo_k <= K <= hi_k):
                    continue
                if oi is not None and oi <= 0:
                    continue
                rows.append((T, float(K), float(iv)))
        if not rows:
            raise ValueError("no valid IV quotes after cleaning")
        strikes = np.array(sorted({r[1] for r in rows}), float)
        mats = np.array(sorted({r[0] for r in rows}), float)
        grid = np.full((len(mats), len(strikes)), np.nan)
        smap = {s: j for j, s in enumerate(strikes)}
        tmap = {t: i for i, t in enumerate(mats)}
        for T, K, iv in rows:
            grid[tmap[T], smap[K]] = iv
        return VolSurface.from_iv_grid(self.spot, r, q, strikes, mats, grid)
