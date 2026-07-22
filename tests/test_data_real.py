"""Offline tests for the RealMarket bridge (no network needed).

A small in-memory snapshot stands in for a real Yahoo download; the same code
path is exercised, so the tests prove the bridge logic (paths / costs / surface)
independently of connectivity.
"""
import math

import numpy as np
import pytest

from hedging.data.real_market import RealMarket


def _make_snapshot():
    # 60 daily closes drifting up, ~16% vol
    rng = np.random.default_rng(7)
    spot0 = 100.0
    closes = [spot0]
    for _ in range(59):
        closes.append(closes[-1] * math.exp(0.0003 + 0.01 * rng.normal()))
    underlying = [{"ts": i, "close": c, "volume": 5_000_000} for i, c in enumerate(closes)]

    def chain(T_days, base_iv):
        calls = []
        for k in [90, 95, 100, 105, 110]:
            # a pronounced smile: IV rises away from ATM (proves curvature)
            iv = base_iv + 0.03 * abs(k - 100) / 10.0
            calls.append({"strike": float(k), "bid": 1.0, "ask": 1.2,
                          "impliedVolatility": iv, "openInterest": 1000})
        return {"expiry": f"T{T_days}", "expiry_days": T_days,
                "calls": calls, "puts": []}

    return {
        "source": "test", "symbol": "TEST", "spot": 100.0,
        "underlying": underlying,
        "expiries": [chain(30, 0.18), chain(60, 0.20), chain(90, 0.22)],
    }


def test_load_and_atm_iv():
    m = RealMarket(_make_snapshot())
    assert m.symbol == "TEST"
    assert 0.10 < m.sigma < 0.30          # ATM IV from near-strike calls
    assert len(m.realized) == 60


def test_paths_single_and_multi():
    m = RealMarket(_make_snapshot())
    one = m.paths(1)
    assert one.shape == (1, 60)
    multi = m.paths(40, n_days=20, seed=3)
    assert multi.shape == (40, 21)
    # all paths start at the same spot
    assert np.allclose(multi[:, 0], m.realized[0])


def test_cost_params_positive():
    m = RealMarket(_make_snapshot())
    cp = m.cost_params()
    assert cp["half_spread"] > 0
    assert cp["commission_per_unit"] >= 0
    assert cp["adv"] > 0


def test_real_surface_captures_smile():
    m = RealMarket(_make_snapshot())
    surf = m.build_surface()
    # query the smile at the first maturity across strikes -> must vary (smile)
    ks = np.array([90, 95, 100, 105, 110])
    T0 = max(m.expiries[0]["expiry_days"], 1) / 365.0
    smile = surf.smile_curve(T0, ks)
    assert smile.max() - smile.min() > 0.005   # real smile curvature present
    assert np.all(np.isfinite(smile))
