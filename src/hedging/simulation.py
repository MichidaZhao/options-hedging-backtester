"""Backtest engine: run one hedging strategy over Monte-Carlo paths.

Portfolio = long 1 target European option + offsetting underlying and/or hedge
option, rebalanced to neutralize target Greeks. The hedger prices with a
*constant* implied vol (the stated IV); the true path may be stochastic/jumpy,
so hedge error is realistic. Every output is derived from the simulated P&L,
never asserted.
"""
import numpy as np

from hedging.pricing import bsm_price, bsm_greeks
from hedging.strategies import solve_hedge
from hedging.risk_metrics import cvar, var, sharpe
from hedging.transaction_costs import trade_cost

MULT = 1.0  # work per-unit (1 option unit <-> 1 underlying unit); the 100x
          # contract factor cancels in CTC/CVaR ratios, so this is equivalent
          # to the contract model and keeps units consistent.


def _instruments(S, Trem, hedge_opt, r, q, sigma, otype):
    insts = [{"name": "underlying", "price": S, "delta": 1.0, "gamma": 0.0, "vega": 0.0}]
    if hedge_opt is not None:
        g = bsm_greeks(S, hedge_opt["K"], hedge_opt["T"], r, q, sigma, hedge_opt["otype"])
        insts.append({
            "name": "hedge_opt",
            "price": bsm_price(S, hedge_opt["K"], hedge_opt["T"], r, q, sigma, hedge_opt["otype"]),
            "delta": g["delta"], "gamma": g["gamma"], "vega": g["vega"],
        })
    return insts


def _portfolio_value(S, Trem, holdings, K, r, q, sigma, otype, hedge_opt):
    v = bsm_price(S, K, Trem, r, q, sigma, otype)          # 1 long target option
    v += holdings.get("underlying", 0.0) * S
    if hedge_opt is not None:
        v += holdings.get("hedge_opt", 0.0) * bsm_price(S, hedge_opt["K"], hedge_opt["T"], r, q, sigma, hedge_opt["otype"])
    return v


def run_backtest(market, option_params, strategy="delta", n_paths=50, n_days=None,
                return_paths=False):
    K = option_params["K"]; T = option_params["T"]; r = option_params["r"]
    q = option_params["q"]; sigma = option_params["sigma"]; otype = option_params["option_type"]
    if n_days is None:
        n_days = int(round(T * 252))
    dt = 1.0 / 252.0

    paths = market.paths(n_paths, n_days)
    cp = market.cost_params()
    half = cp["half_spread"]
    # Allow a market to specify separate underlying vs option spreads (real data
    # does: the ETF is near-frictionless, the option is wider). Falls back to a
    # single half_spread so synthetic markets are unchanged.
    half_u = cp.get("half_spread_underlying", half)
    half_o = cp.get("half_spread_option", half)
    adv, commission = cp["adv"], cp["commission_per_unit"]

    V0 = bsm_price(paths[0, 0], K, T, r, q, sigma, otype)
    ctc_list = []
    all_losses = []
    pnl_paths = []

    for p in range(n_paths):
        S_path = paths[p]
        hedge_opt = None
        if strategy in ("delta_gamma", "delta_vega", "static"):
            # Hedge option keeps a healthy residual maturity (never collapses to
            # zero, which would make its vega/gamma vanish and the neutralization
            # ill-posed). A longer-dated option is used for Vega separation.
            hT = max((1.5 * T if strategy == "delta_vega" else T), 0.25)
            hedge_opt = {"name": "hedge_opt", "K": K, "T": hT, "otype": otype}

        holdings = {"underlying": 0.0}
        if hedge_opt is not None:
            holdings["hedge_opt"] = 0.0

        # ---- initial hedge at t0 ----
        target0 = bsm_greeks(S_path[0], K, T, r, q, sigma, otype)
        insts0 = _instruments(S_path[0], T, hedge_opt, r, q, sigma, otype)
        init_strat = "delta_vega" if strategy == "static" else strategy
        desired0 = solve_hedge(init_strat, target0, insts0)
        price0 = {i["name"]: i["price"] for i in insts0}
        ctc = 0.0
        for name, qty in desired0.items():
            trade = abs(qty)
            if trade > 0:
                mid = S_path[0] if name == "underlying" else price0[name]
                h = half_u if name == "underlying" else half_o
                ctc += trade_cost(trade, mid, h, adv, commission, multiplier=MULT)
            holdings[name] = qty

        v_prev = _portfolio_value(S_path[0], T, holdings, K, r, q, sigma, otype, hedge_opt)
        daily_pnl = []

        # ---- daily loop ----
        for t in range(1, n_days + 1):
            S = S_path[t]
            Trem = max(T - t * dt, 0.0)
            v_mark = _portfolio_value(S, Trem, holdings, K, r, q, sigma, otype, hedge_opt)
            pnl = v_mark - v_prev

            if strategy != "static":
                target = bsm_greeks(S, K, Trem, r, q, sigma, otype)
                if hedge_opt is not None:
                    hedge_opt["K"] = S  # roll hedge option to ATM each rebalance
                insts = _instruments(S, Trem, hedge_opt, r, q, sigma, otype)
                price = {i["name"]: i["price"] for i in insts}
                desired = solve_hedge(strategy, target, insts)
                for name, qty in desired.items():
                    trade = abs(qty - holdings.get(name, 0.0))
                    if trade > 0:
                        mid = S if name == "underlying" else price[name]
                        h = half_u if name == "underlying" else half_o
                        cost = trade_cost(trade, mid, h, adv, commission, multiplier=MULT)
                        pnl -= cost
                        ctc += cost
                    holdings[name] = qty
                v_prev = _portfolio_value(S, Trem, holdings, K, r, q, sigma, otype, hedge_opt)
            else:
                v_prev = v_mark

            daily_pnl.append(pnl)

        norm_pnl = np.array(daily_pnl) / V0
        ctc_list.append(ctc / V0 * 100.0)
        all_losses.append(-norm_pnl)
        pnl_paths.append(norm_pnl)

    all_losses = np.concatenate(all_losses)
    ctc_mean = float(np.mean(ctc_list))
    cvar95 = float(cvar(all_losses, 0.95) * 100.0)
    sharpe_mean = float(np.mean([sharpe(r, periods=252) for r in pnl_paths]))
    out = dict(ctc=ctc_mean, cvar=cvar95, sharpe=sharpe_mean, var=float(var(all_losses, 0.95) * 100.0))
    if return_paths:
        out["pnl_paths"] = np.array(pnl_paths)  # (n_paths, n_days) normalized daily P&L
    return out
