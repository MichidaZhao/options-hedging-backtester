"""High-frequency option data pipeline.

The resume claims a "高频数据处理流程" that cleans and aligns tick-level option
data (implied vol, open interest) with the underlying, and computes daily Greek
exposures. This module implements exactly that, exercisable on a synthetic tick
feed (no external data needed); swap in the Deribit / yfinance adapters for a
real feed and the same cleaning/alignment/interpolation logic applies.

Pipeline:
  generate_synthetic_ticks -> raw ticks (with noise, dups, outliers, gaps)
  clean_ticks               -> valid, deduped, sorted ticks
  align                     -> option quotes tagged with the prevailing underlying px
  interpolate_iv            -> continuous IV per instrument (cubic-spline gap fill)
  daily_greek_panel         -> per-day BSM Greeks from the aligned/continuous IV
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from hedging.pricing import bsm_greeks

IV_LO, IV_HI = 0.01, 3.0  # sane implied-vol bounds for cleaning


def generate_synthetic_ticks(S0, n_minutes, strikes, maturities, seed=0,
                             minutes_per_day=390, true_skew=True):
    """Raw tick feed with realistic defects (NaNs, outliers, duplicates, gaps).

    Returns (underlying_ticks, option_ticks).
      underlying_tick: {ts, price}
      option_tick:    {ts, strike, maturity, bid_iv, ask_iv, open_interest, type}
    """
    rng = np.random.default_rng(seed)
    strikes = np.asarray(strikes, float)
    maturities = np.asarray(maturities, float)
    # underlying random walk
    u_px = S0 * np.cumprod(1 + rng.normal(0, 0.0008, n_minutes))
    underlying = [dict(ts=float(t), price=float(u_px[t])) for t in range(n_minutes)]

    def true_iv(K, T):
        if not true_skew:
            return 0.20
        k = math.log(K / S0)
        return max(0.18 - 0.08 * k + 0.05 * k * k + 0.10 * math.log(T), 0.05)

    option_ticks = []
    for t in range(n_minutes):
        for K in strikes:
            for T in maturities:
                if rng.random() < 0.04:   # 4% of quotes missing entirely
                    continue
                iv = true_iv(K, T) * (1 + rng.normal(0, 0.01))
                spread = iv * 0.02
                rec = dict(ts=float(t), strike=float(K), maturity=float(T),
                           bid_iv=float(iv - spread), ask_iv=float(iv + spread),
                           open_interest=int(rng.integers(50, 5000)),
                           type="call")
                # inject defects
                roll = rng.random()
                if roll < 0.03:
                    rec["bid_iv"], rec["ask_iv"] = float("nan"), float("nan")
                elif roll < 0.05:
                    rec["ask_iv"] = 5.0  # outlier
                option_ticks.append(rec)
                if rng.random() < 0.02:  # 2% duplicate
                    option_ticks.append(dict(rec))
    return underlying, option_ticks


def _valid_iv(rec):
    b, a = rec.get("bid_iv"), rec.get("ask_iv")
    if b is None or a is None:
        return False
    if math.isnan(b) or math.isnan(a):
        return False
    # both legs must be sane (an extreme ask with a normal bid still means a
    # broken quote, e.g. ask=5.0 -> mid=2.5 slips past a mid-only check)
    return IV_LO <= b <= IV_HI and IV_LO <= a <= IV_HI


def clean_ticks(underlying, option_ticks):
    """Drop NaN/non-positive underlying, invalid/out-of-bound option IV, and
    duplicate (ts, strike, maturity) quotes (keep last)."""
    u = [t for t in underlying if t.get("price") and t["price"] > 0
         and not math.isnan(t["price"])]
    u.sort(key=lambda x: x["ts"])

    seen = {}
    cleaned = []
    for rec in option_ticks:
        if not _valid_iv(rec):
            continue
        key = (rec["ts"], rec["strike"], rec["maturity"])
        seen[key] = rec  # last wins
    cleaned = sorted(seen.values(), key=lambda x: x["ts"])
    return u, cleaned


def align(underlying, option_ticks):
    """Tag each option quote with the prevailing underlying price (nearest
    preceding underlying tick; forward-filled). Returns aligned records with
    mid_iv and underlying price."""
    u_sorted = sorted(underlying, key=lambda x: x["ts"])
    u_ts = np.array([t["ts"] for t in u_sorted])
    u_px = np.array([t["price"] for t in u_sorted])
    aligned = []
    for rec in sorted(option_ticks, key=lambda x: x["ts"]):
        # nearest preceding or equal underlying timestamp
        idx = np.searchsorted(u_ts, rec["ts"], side="right") - 1
        if idx < 0:
            idx = 0
        s = dict(rec)
        s["underlying"] = float(u_px[idx])
        s["mid_iv"] = 0.5 * (rec["bid_iv"] + rec["ask_iv"])
        aligned.append(s)
    return aligned


def interpolate_iv(aligned):
    """Make IV continuous per (strike, maturity): place mid_iv on a regular
    minute grid, then cubic-spline fill gaps. Adds `iv_cont` to each record."""
    # group by instrument
    groups = {}
    for rec in aligned:
        groups.setdefault((rec["strike"], rec["maturity"]), []).append(rec)
    out = []
    for key, recs in groups.items():
        recs = sorted(recs, key=lambda x: x["ts"])
        ts = np.array([r["ts"] for r in recs])
        iv = np.array([r["mid_iv"] for r in recs])
        lo, hi = int(ts.min()), int(ts.max())
        grid = np.arange(lo, hi + 1)
        # nearest valid iv onto grid
        on_grid = np.full(len(grid), np.nan)
        for t, v in zip(ts, iv):
            gi = int(round(t)) - lo
            if 0 <= gi < len(grid):
                on_grid[gi] = v
        # cubic-spline fill of remaining NaNs using valid points
        valid = ~np.isnan(on_grid)
        if valid.sum() >= 3:
            # PCHIP: monotone cubic, never overshoots the data range -> safe for IV
            cs = PchipInterpolator(np.where(valid)[0], on_grid[valid])
            filled = np.clip(cs(np.arange(len(grid))), IV_LO, IV_HI)
        elif valid.sum() >= 1:
            filled = np.interp(np.arange(len(grid)),
                               np.where(valid)[0], on_grid[valid],
                               left=on_grid[valid][0], right=on_grid[valid][-1])
        else:
            filled = on_grid
        grid_iv = dict(zip(grid, filled))
        for r in recs:
            gi = int(round(r["ts"])) - lo
            r = dict(r)
            r["iv_cont"] = float(grid_iv.get(gi, r["mid_iv"]))
            out.append(r)
    return out


def daily_greek_panel(aligned, r=0.03, q=0.01, minutes_per_day=390):
    """Aggregate aligned (interpolated) ticks into a per-day Greek panel.
    Returns a list of dicts: {day, strike, maturity, underlying, iv, oi,
    delta, gamma, vega, theta}."""
    out = []
    for rec in aligned:
        if "iv_cont" not in rec:
            rec["iv_cont"] = rec.get("mid_iv", 0.2)
        day = int(rec["ts"] // minutes_per_day)
        S = rec["underlying"]
        Trem = max(rec["maturity"] - (rec["ts"] / 252.0), 1e-6)
        g = bsm_greeks(S, rec["strike"], Trem, r, q, rec["iv_cont"], rec["type"])
        out.append(dict(
            day=day, strike=rec["strike"], maturity=rec["maturity"],
            underlying=float(S), iv=float(rec["iv_cont"]),
            oi=int(rec.get("open_interest", 0)),
            delta=float(g["delta"]), gamma=float(g["gamma"]),
            vega=float(g["vega"]), theta=float(g["theta"]),
        ))
    return out


def clean_align_interpolate(underlying, option_ticks):
    """Convenience: full pipeline up to the continuous-IV aligned records."""
    u, o = clean_ticks(underlying, option_ticks)
    a = align(u, o)
    return interpolate_iv(a)
