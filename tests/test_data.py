import numpy as np
from hedging.data.market_sim import generate_path, SCENARIOS


def test_path_shape_and_positive():
    path = generate_path("S1", n_days=252, seed=42, S0=100)
    assert len(path) == 253  # n_days + 1 (t0)
    assert (path > 0).all()


def test_reproducible():
    p1 = generate_path("S1", 252, 42, 100)
    p2 = generate_path("S1", 252, 42, 100)
    assert np.allclose(p1, p2)


def test_extreme_scenario_has_fatter_tails():
    # Extreme scenario must show larger typical max daily move than Low regime,
    # aggregated over many seeds (a single path may randomly lack a jump).
    def max_move(sc):
        return [np.max(np.abs(np.diff(np.log(generate_path(sc, 252, s, 100)))))
                for s in range(40)]
    extreme = np.mean(max_move("S6"))
    low = np.mean(max_move("S1"))
    assert extreme > low  # extreme regime has fatter tails


def test_real_adapters_importable():
    from hedging.data.deribit import DeribitAdapter
    from hedging.data.yfinance_src import YFinanceAdapter
    assert DeribitAdapter is not None
    assert YFinanceAdapter is not None
