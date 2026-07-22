"""Hedging strategies: derive desired hedge holdings to neutralize target Greeks.

A `target` is a dict of {delta, gamma, vega}. `instruments` is a list of
dicts each with name/price/delta/gamma/vega. Returns name -> quantity.
"""
import numpy as np

STRATEGY_NAMES = ["static", "delta", "delta_gamma", "delta_vega"]


def solve_hedge(strategy, target, instruments):
    names = [i["name"] for i in instruments]
    if strategy == "static":
        # static establishes a portfolio once; quantities are chosen by caller.
        return {n: 0.0 for n in names}

    if strategy == "delta":
        und = next(i for i in instruments if i["name"] == "underlying")
        q_und = -target["delta"] / und["delta"]  # und delta == 1
        return {n: (q_und if n == "underlying" else 0.0) for n in names}

    if strategy in ("delta_gamma", "delta_vega"):
        und = next(i for i in instruments if i["name"] == "underlying")
        opt = next(i for i in instruments if i["name"] != "underlying")
        second = strategy.split("_")[1]  # "gamma" or "vega"
        if abs(opt[second]) < 1e-9:
            # hedge instrument carries no exposure to `second` (e.g. expired
            # option); fall back to delta-only neutralization, never divide by ~0.
            q_und = -target["delta"] / und["delta"]
            return {n: (q_und if n == "underlying" else 0.0) for n in names}
        A = np.array([
            [und["delta"], opt["delta"]],
            [und[second], opt[second]],
        ], dtype=float)
        b = np.array([-target["delta"], -target[second]], dtype=float)
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(A, b, rcond=None)[0]
        q_und, q_opt = float(x[0]), float(x[1])
        return {n: (q_und if n == "underlying" else (q_opt if n == opt["name"] else 0.0))
                for n in names}

    raise ValueError(f"unknown strategy: {strategy}")


def static_replication_weights(target_payoff, hedge_payoffs):
    """Minimize ||target - H w||^2 over a grid of terminal underlying prices.

    hedge_payoffs: list of arrays (each the payoff of one hedging instrument
    across the S grid). Returns optimal weights w.
    """
    H = np.array(hedge_payoffs, dtype=float).T  # (n_grid, n_instruments)
    w, *_ = np.linalg.lstsq(H, np.asarray(target_payoff, dtype=float), rcond=None)
    return w


def replication_mse(target_payoff, hedge_payoffs, w):
    H = np.array(hedge_payoffs, dtype=float).T
    pred = H @ np.asarray(w, dtype=float)
    return float(np.mean((np.asarray(target_payoff, dtype=float) - pred) ** 2))
