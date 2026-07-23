import math
from hedging.simulation import run_backtest
from hedging.data.market_sim import SyntheticMarket


def test_backtest_runs_all_strategies():
    opt = dict(K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, option_type="call")
    for strat in ["static", "delta", "delta_gamma", "delta_vega"]:
        mkt = SyntheticMarket("S1", seed=1, S0=100)
        res = run_backtest(mkt, opt, strategy=strat, n_paths=10)
        assert "ctc" in res and "cvar" in res and "sharpe" in res
        assert res["ctc"] >= 0
        assert math.isfinite(res["cvar"])


def test_low_liquidity_cost_higher():
    opt = dict(K=100, T=1.0, r=0.05, q=0.0, sigma=0.2, option_type="call")
    hi = run_backtest(SyntheticMarket("S1", seed=3, S0=100), opt, "delta", n_paths=8)["ctc"]
    lo = run_backtest(SyntheticMarket("S4", seed=3, S0=100), opt, "delta", n_paths=8)["ctc"]
    assert lo > hi  # liquidity premium raises cost
