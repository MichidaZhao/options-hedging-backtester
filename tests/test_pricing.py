import math
import numpy as np
from hedging.pricing import bsm_price, bsm_greeks, norm_cdf, norm_pdf


def test_norm_helpers():
    assert abs(norm_cdf(0) - 0.5) < 1e-12
    assert abs(norm_pdf(0) - 1 / math.sqrt(2 * math.pi)) < 1e-12


def test_bsm_call_known_value():
    # Textbook example: S=K=100, r=5%, q=0, sigma=20%, T=1y
    price = bsm_price(S=100, K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, option_type="call")
    assert abs(price - 10.4506) < 1e-3


def test_put_call_parity():
    C = bsm_price(100, 100, 1.0, 0.05, 0.0, 0.2, "call")
    P = bsm_price(100, 100, 1.0, 0.05, 0.0, 0.2, "put")
    # C - P = S e^{-qT} - K e^{-rT}  (q=0 here)
    assert abs((C - P) - (100 - 100 * math.exp(-0.05))) < 1e-6


def test_greeks_vs_finite_diff():
    g = bsm_greeks(100, 100, 1.0, 0.05, 0.0, 0.2, "call")
    h = 1e-4
    d_up = bsm_price(100 + h, 100, 1.0, 0.05, 0.0, 0.2, "call")
    d_dn = bsm_price(100 - h, 100, 1.0, 0.05, 0.0, 0.2, "call")
    assert abs(g["delta"] - (d_up - d_dn) / (2 * h)) < 1e-4
    # vega is per 1.0 change in sigma (not 1%)
    v_up = bsm_price(100, 100, 1.0, 0.05, 0.0, 0.2 + h, "call")
    v_dn = bsm_price(100, 100, 1.0, 0.05, 0.0, 0.2 - h, "call")
    assert abs(g["vega"] - (v_up - v_dn) / (2 * h)) < 1e-3
    # gamma
    g_up = bsm_greeks(100 + h, 100, 1.0, 0.05, 0.0, 0.2, "call")["delta"]
    g_dn = bsm_greeks(100 - h, 100, 1.0, 0.05, 0.0, 0.2, "call")["delta"]
    assert abs(g["gamma"] - (g_up - g_dn) / (2 * h)) < 1e-4


def test_deep_itm_call_delta_one():
    g = bsm_greeks(200, 100, 0.5, 0.05, 0.0, 0.2, "call")
    assert abs(g["delta"] - 1.0) < 1e-3
