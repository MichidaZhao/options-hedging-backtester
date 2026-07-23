#!/usr/bin/env python3
"""Command-line entry point for fetching a real Yahoo Finance snapshot.

Writes ``data/yfinance_snapshot.json`` (git-ignored). Run from the repo root:

    python scripts/fetch_snapshot.py                 # SPY, 1y history, nearest expiries
    python scripts/fetch_snapshot.py SPY 2y 3        # symbol, period, expiry index (0=nearest)
    python scripts/fetch_snapshot.py GLD 1y 1
"""
import os
import sys

# Allow `python scripts/fetch_snapshot.py` to import the package without install.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hedging.data.ingest import fetch  # noqa: E402


def main(argv):
    sym = argv[1] if len(argv) > 1 else "SPY"
    per = argv[2] if len(argv) > 2 else "1y"
    ei = [int(x) for x in argv[3].split(",")] if len(argv) > 3 else None
    fetch(sym, per, ei)


if __name__ == "__main__":
    main(sys.argv)
