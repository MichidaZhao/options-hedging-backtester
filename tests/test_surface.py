import math

import numpy as np

from hedging.volatility_surface import VolSurface, implied_vol, make_skew_chain
from hedging.pricing import bsm_price


def test_implied_vol_roundtrip():
    S, K, T, r, q = 100.0, 105.0, 0.5, 0.03, 0.01
    sigma = 0.22
    px = bsm_price(S, K, T, r, q, sigma, "call")
    iv = implied_vol(px, S, K, T, r, q, "call")
    assert abs(iv - sigma) < 1e-3
    # out-of-bounds price (below intrinsic) -> NaN
    # S=100, K=90 in-the-money call has intrinsic 10; price 5 is impossible.
    assert math.isnan(implied_vol(5.0, 100.0, 90.0, T, r, q, "call"))


def test_surface_recovers_skew_smile():
    # Build a chain with a known skew+smile, calibrate, and check recovery.
    S, r, q = 100.0, 0.03, 0.01
    strikes = np.linspace(80, 120, 21)
    mats = [0.08, 0.25, 0.5, 1.0]
    chain, true_grid = make_skew_chain(S, r, q, strikes, mats, seed=3)
    surf = VolSurface.from_chain(S, r, q, chain)
    # At the middle maturity, recovered IV must track the true smile closely.
    T = 0.5
    rec = surf.smile_curve(T, strikes)
    true_iv = [true_grid[mats.index(T), j] for j in range(len(strikes))]
    err = np.max(np.abs(rec - np.array(true_iv)))
    assert err < 0.02, f"smile recovery error {err:.4f} too large"


def test_surface_is_continuous_in_strike():
    S, r, q = 100.0, 0.03, 0.01
    strikes = np.linspace(85, 115, 15)
    mats = [0.1, 0.3, 0.6]
    chain, _ = make_skew_chain(S, r, q, strikes, mats, seed=1)
    surf = VolSurface.from_chain(S, r, q, chain)
    # Step K in tiny increments; IV should not jump.
    T = 0.3
    ks = np.linspace(90, 110, 200)
    ivs = [surf.iv(k, T) for k in ks]
    jumps = np.abs(np.diff(ivs))
    assert np.max(jumps) < 0.01, "surface is not continuous in strike"


def test_surface_interpolates_across_maturity():
    S, r, q = 100.0, 0.03, 0.01
    strikes = np.linspace(90, 110, 11)
    mats = [0.1, 0.5, 1.0]
    chain, _ = make_skew_chain(S, r, q, strikes, mats, seed=2)
    surf = VolSurface.from_chain(S, r, q, chain)
    # Query at an intermediate maturity not in the grid.
    iv_mid = surf.iv(100.0, 0.3)
    iv_a = surf.iv(100.0, 0.1)
    iv_b = surf.iv(100.0, 0.5)
    assert iv_a <= iv_mid <= iv_b or iv_b <= iv_mid <= iv_a
    assert np.isfinite(iv_mid)
