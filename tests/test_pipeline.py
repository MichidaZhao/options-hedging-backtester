import math

import numpy as np

from hedging.data.pipeline import (
    generate_synthetic_ticks,
    clean_ticks,
    align,
    interpolate_iv,
    daily_greek_panel,
    clean_align_interpolate,
)


def _feed():
    strikes = [95.0, 100.0, 105.0]
    mats = [0.08, 0.25]
    u, o = generate_synthetic_ticks(100.0, 300, strikes, mats, seed=5)
    return u, o, strikes, mats


def test_clean_removes_defects():
    u, o, _, _ = _feed()
    # raw feed contains NaNs / outliers / dups
    raw_nan = sum(1 for r in o if math.isnan(r.get("bid_iv", 0)) or math.isnan(r.get("ask_iv", 0)))
    raw_dup = len(o) - len({(r["ts"], r["strike"], r["maturity"]) for r in o})
    assert raw_nan > 0 and raw_dup > 0
    u2, o2 = clean_ticks(u, o)
    # after cleaning: no NaN IV, no IV out of bounds, no duplicates
    for r in o2:
        mid = 0.5 * (r["bid_iv"] + r["ask_iv"])
        assert 0.01 <= mid <= 3.0
    keys = {(r["ts"], r["strike"], r["maturity"]) for r in o2}
    assert len(keys) == len(o2)


def test_align_tags_underlying():
    u, o, _, _ = _feed()
    u2, o2 = clean_ticks(u, o)
    a = align(u2, o2)
    assert len(a) == len(o2)
    for r in a:
        assert "underlying" in r and r["underlying"] > 0
        assert "mid_iv" in r


def test_interpolate_fills_gaps():
    u, o, _, _ = _feed()
    a = clean_align_interpolate(u, o)
    # every record gets a finite continuous IV
    assert all(math.isfinite(r["iv_cont"]) for r in a)
    # continuity check within one instrument
    groups = {}
    for r in a:
        groups.setdefault((r["strike"], r["maturity"]), []).append(r)
    for recs in groups.values():
        recs = sorted(recs, key=lambda x: x["ts"])
        ivs = [r["iv_cont"] for r in recs]
        # no extreme jumps between consecutive minutes
        assert np.max(np.abs(np.diff(ivs))) < 0.05


def test_daily_greek_panel_finite():
    u, o, _, _ = _feed()
    a = clean_align_interpolate(u, o)
    panel = daily_greek_panel(a, r=0.03, q=0.01)
    assert len(panel) > 0
    for row in panel:
        assert math.isfinite(row["delta"]) and math.isfinite(row["gamma"])
        assert math.isfinite(row["vega"]) and math.isfinite(row["theta"])
        assert row["oi"] >= 0
