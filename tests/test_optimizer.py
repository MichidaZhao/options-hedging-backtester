import numpy as np

from hedging.optimization import (
    mean_variance_weights,
    select_strategy,
    risk_adjusted_improvement,
)


def _toy():
    rng = np.random.default_rng(0)
    n = 500
    # delta: low return, low vol. gamma: high return, higher vol.
    delta = rng.normal(0.0002, 0.004, n)
    gamma = rng.normal(0.0005, 0.006, n)
    vega = rng.normal(0.0001, 0.005, n)
    static = rng.normal(0.0000, 0.009, n)
    return {"static": static, "delta": delta, "delta_gamma": gamma, "delta_vega": vega}


def test_weights_sum_to_one_and_long_only():
    d = _toy()
    mat = np.array([d[n] for n in d])
    w = mean_variance_weights(mat, long_only=True)
    assert abs(w.sum() - 1.0) < 1e-6
    assert np.all(w >= -1e-9)


def test_optimizer_concentrates_on_best_sharpe():
    # Make delta_gamma dominate (much higher Sharpe); weights should favor it.
    d = _toy()
    rng = np.random.default_rng(7)
    d["delta_gamma"] = rng.normal(0.0010, 0.004, 500)  # high return, modest vol
    mat = np.array([d[n] for n in d])
    w = mean_variance_weights(mat, long_only=True)
    names = list(d.keys())
    assert names[np.argmax(w)] == "delta_gamma"
    assert w[names.index("delta_gamma")] > 0.5


def test_select_strategy_picks_max_sharpe():
    d = _toy()
    rng = np.random.default_rng(7)
    d["delta_gamma"] = rng.normal(0.0010, 0.004, 500)
    name, w, score = select_strategy(d, criterion="sharpe")
    assert name == "delta_gamma"
    assert abs(w.sum() - 1.0) < 1e-9


def test_improvement_computed_and_reproducible():
    d = _toy()
    res = risk_adjusted_improvement(d, baseline="delta", criterion="sharpe")
    # improvement_pct must be finite and the formula is internally consistent
    denom = abs(res["baseline_sharpe"]) if abs(res["baseline_sharpe"]) > 1e-9 else 1e-9
    expected = (res["opt_sharpe"] - res["baseline_sharpe"]) / denom * 100.0
    assert abs(expected - res["improvement_pct"]) < 1e-6
    # running twice yields identical numbers (deterministic given inputs)
    res2 = risk_adjusted_improvement(d, baseline="delta", criterion="sharpe")
    assert res["improvement_pct"] == res2["improvement_pct"]
    assert 0.0 <= sum(res["weights"].values()) <= 1.0 + 1e-9


def test_cvar_branch_reports_tail_reduction():
    # Construct strategies where one clearly has the lowest tail risk.
    rng = np.random.default_rng(1)
    n = 600
    safe = rng.normal(-0.0001, 0.002, n)      # low vol -> low tail risk
    risky = rng.normal(-0.0002, 0.020, n)     # high vol -> high tail risk
    d = {"static": risky, "delta": safe, "delta_gamma": rng.normal(-0.0003, 0.006, n),
         "delta_vega": rng.normal(-0.0002, 0.009, n)}  # delta is clearly safest
    res = risk_adjusted_improvement(d, baseline="delta", criterion="cvar")
    # CVaR branch must select the lowest-tail-risk strategy and report a
    # tail_reduction_pct that matches (base - opt)/base.
    assert res["selected"] == "delta"
    denom = abs(res["baseline_cvar"]) if abs(res["baseline_cvar"]) > 1e-9 else 1e-9
    expected = (res["baseline_cvar"] - res["opt_cvar"]) / denom * 100.0
    assert abs(expected - res["tail_reduction_pct"]) < 1e-6
    assert res["tail_reduction_pct"] >= -1e-6  # delta vs itself -> ~0, not negative
