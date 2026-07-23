from hedging.market_regimes import classify_volatility_regime, classify_liquidity_regime, SCENARIOS


def test_vol_regime():
    assert classify_volatility_regime(15) == "Low"
    assert classify_volatility_regime(25) == "Med"
    assert classify_volatility_regime(40) == "High"
    assert classify_volatility_regime(50) == "Extreme"


def test_liq_regime():
    assert classify_liquidity_regime(0.5, 40000) == "High"
    assert classify_liquidity_regime(1.0, 20000) == "Medium"
    assert classify_liquidity_regime(3.0, 5000) == "Low"


def test_scenarios_defined():
    assert set(SCENARIOS.keys()) == {"S1", "S2", "S3", "S4", "S5", "S6", "S7"}


def test_persistent_filter_keeps_streaks():
    from hedging.market_regimes import persistent_regime
    # a 3-day blip inside Low should be dropped (needs >=5 consecutive)
    vix = [15] * 4 + [50] * 3 + [15] * 4
    out = persistent_regime(vix, window=5)
    # first 4 Low not persistent yet -> None; the 50 spike only 3 days -> None
    assert all(x is None for x in out[:11])
