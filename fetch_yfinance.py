#!/usr/bin/env python3
"""Fetch a REAL market snapshot from Yahoo Finance and save it offline.

WHY
  The analysis sandbox can reach Yahoo Finance (price history + option chains),
  so we can upgrade the backtest from synthetic data to REAL market data.
  This script downloads once and writes `data/yfinance_snapshot.json` so the
  engine can run fully offline (no flaky network dependency at analysis time).

USAGE
  python3 fetch_yfinance.py                 # SPY, 1y history, nearest expiry
  python3 fetch_yfinance.py SPY 2y 3        # symbol, period, expiry index (0=nearest)
  python3 fetch_yfinance.py GLD 1y 1

NOTE ON OPTION TYPE
  US single-stock / ETF options (SPY, GLD, ...) are AMERICAN. The thesis studies
  EUROPEAN options. For short-dated, near-ATM contracts the early-exercise premium
  is negligible, so BSM (European) hedging is a fine approximation -- but flag this
  in any write-up. For genuinely European underlyings, use Deribit (crypto) or a
  true-European source; Deribit's host is currently blocked by the sandbox proxy.
"""
import json
import os
import sys
import time
import datetime

import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "yfinance_snapshot.json")


def _row(rec, cols):
    out = {}
    for c in cols:
        if c in rec.index:
            v = rec[c]
            if v is None or (hasattr(v, "isna") and bool(v.isna())):
                out[c] = None
            else:
                out[c] = float(v) if hasattr(v, "item") else v
    return out


def _pick_expiries(expirations, targets=(30, 60, 90)):
    """Pick expiries closest to the target day counts (multi-maturity surface)."""
    today = datetime.datetime.now()
    days = [(datetime.datetime.strptime(e, "%Y-%m-%d") - today).days for e in expirations]
    chosen = []
    for tg in targets:
        best = min(range(len(days)), key=lambda i: abs(days[i] - tg))
        if expirations[best] not in chosen:
            chosen.append(expirations[best])
    return chosen


def fetch(symbol="SPY", period="1y", expiry_indices=None):
    """Fetch 1y underlying history + option chains for several expiries.

    expiry_indices: explicit list (e.g. [10, 15, 20]); if None, auto-pick
    expiries near 30/60/90 days to build a real multi-maturity IV surface.
    """
    t = yf.Ticker(symbol)
    hist = t.history(period=period, interval="1d")
    if len(hist) == 0:
        raise RuntimeError(f"no history for {symbol}")
    underlying = [
        {
            "ts": int(hist.index[i].timestamp()),
            "close": float(hist["Close"].iloc[i]),
            "volume": int(hist["Volume"].iloc[i]) if not hist["Volume"].isna().iloc[i] else 0,
        }
        for i in range(len(hist))
    ]
    spot = float(hist["Close"].iloc[-1])

    expirations = list(t.options)
    if not expirations:
        raise RuntimeError(f"{symbol} has no option chain on Yahoo")
    if expiry_indices is None:
        chosen = _pick_expiries(expirations)
    else:
        chosen = [expirations[min(i, len(expirations) - 1)] for i in expiry_indices]

    cols = ["strike", "bid", "ask", "impliedVolatility", "openInterest",
            "lastPrice", "volume", "delta", "gamma", "vega", "theta"]
    exp_list = []
    for exp in chosen:
        chain = t.option_chain(exp)
        exp_list.append({
            "expiry": exp,
            "expiry_days": round((datetime.datetime.strptime(exp, "%Y-%m-%d")
                                  - datetime.datetime.now()).days),
            "calls": [_row(r, cols) for _, r in chain.calls.iterrows()],
            "puts": [_row(r, cols) for _, r in chain.puts.iterrows()],
        })

    snap = {
        "source": "yahoo_finance",
        "symbol": symbol,
        "fetched_at": int(time.time()),
        "period": period,
        "spot": spot,
        "underlying": underlying,
        "expiries": exp_list,
        # legacy single-expiry fields kept for backward compat (first expiry)
        "expiry": exp_list[0]["expiry"],
        "expiry_days": exp_list[0]["expiry_days"],
        "calls": exp_list[0]["calls"],
        "puts": exp_list[0]["puts"],
    }
    os.makedirs(DATA, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(snap, f, indent=2)
    print(f"Saved {OUT}")
    print(f"  symbol={symbol} spot={spot:.2f}  underlying rows={len(underlying)}")
    for e in exp_list:
        print(f"  expiry={e['expiry']} (T~{e['expiry_days']}d)  "
              f"calls={len(e['calls'])} puts={len(e['puts'])}")
    return snap


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    per = sys.argv[2] if len(sys.argv) > 2 else "1y"
    # optional explicit expiry indices
    ei = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    fetch(sym, per, ei)
