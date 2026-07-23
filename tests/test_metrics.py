import numpy as np
from hedging.risk_metrics import var, cvar, sharpe


def test_var_known():
    losses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    assert abs(var(losses, 0.95) - 10.0) < 1e-9
    assert abs(cvar(losses, 0.95) - 10.0) < 1e-9


def test_cvar_ge_var():
    rng = np.random.default_rng(1)
    losses = rng.gamma(2.0, 1.0, 500)
    assert cvar(losses) >= var(losses) - 1e-12


def test_cvar_zero():
    assert cvar(np.zeros(10)) == 0.0


def test_sharpe_zero_std():
    assert sharpe(np.ones(20)) == 0.0


def test_sharpe_positive_for_positive_returns():
    r = np.random.default_rng(2).normal(0.001, 0.01, 250)
    assert sharpe(r) > 0
