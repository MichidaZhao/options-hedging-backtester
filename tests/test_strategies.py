import numpy as np
from hedging.pricing import bsm_greeks, bsm_price
from hedging.strategies import solve_hedge, static_replication_weights, replication_mse


def test_delta_hedge_neutral():
    target = {"delta": 0.5, "gamma": 0.1, "vega": 0.2}
    insts = [{"name": "underlying", "price": 100, "delta": 1.0, "gamma": 0.0, "vega": 0.0}]
    q = solve_hedge("delta", target, insts)
    port_delta = target["delta"] + q["underlying"] * 1.0
    assert abs(port_delta) < 1e-9


def test_delta_gamma_neutral():
    g = bsm_greeks(100, 100, 0.5, 0.05, 0.0, 0.2, "call")
    target = {"delta": 0.5, "gamma": 0.05, "vega": 0.1}
    insts = [
        {"name": "underlying", "price": 100, "delta": 1.0, "gamma": 0.0, "vega": 0.0},
        {"name": "opt", "price": bsm_price(100, 100, 0.5, 0.05, 0.0, 0.2, "call"),
         "delta": g["delta"], "gamma": g["gamma"], "vega": g["vega"]},
    ]
    q = solve_hedge("delta_gamma", target, insts)
    port_delta = target["delta"] + q["underlying"] * 1.0 + q["opt"] * g["delta"]
    port_gamma = target["gamma"] + q["opt"] * g["gamma"]
    assert abs(port_delta) < 1e-6
    assert abs(port_gamma) < 1e-6


def test_delta_vega_neutral():
    g = bsm_greeks(100, 100, 0.5, 0.05, 0.0, 0.2, "call")
    target = {"delta": 0.5, "gamma": 0.05, "vega": 0.3}
    insts = [
        {"name": "underlying", "price": 100, "delta": 1.0, "gamma": 0.0, "vega": 0.0},
        {"name": "opt", "price": bsm_price(100, 100, 0.5, 0.05, 0.0, 0.2, "call"),
         "delta": g["delta"], "gamma": g["gamma"], "vega": g["vega"]},
    ]
    q = solve_hedge("delta_vega", target, insts)
    port_delta = target["delta"] + q["underlying"] * 1.0 + q["opt"] * g["delta"]
    port_vega = target["vega"] + q["opt"] * g["vega"]
    assert abs(port_delta) < 1e-6
    assert abs(port_vega) < 1e-6


def test_perfect_static_replication():
    # replicate a call payoff with itself -> MSE ~ 0
    S = np.linspace(50, 150, 200)
    K = 100
    target = np.maximum(S - K, 0.0)
    hedges = [target]  # the option itself
    w = static_replication_weights(target, hedges)
    assert abs(w[0] - 1.0) < 1e-6
    assert replication_mse(target, hedges, w) < 1e-9
