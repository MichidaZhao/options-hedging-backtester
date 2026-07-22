"""Transaction-cost model: spread + commission + market impact (Almgren-Chriss sqrt law)."""
import numpy as np


def trade_cost(abs_qty, mid_price, half_spread_pct, adv, commission_per_unit,
               eta_perm=0.1, eta_temp=0.1, multiplier=100.0):
    """Cost of executing |abs_qty| contracts/shares at `mid_price`.

    - spread cost: one-way half-spread (implementation shortfall vs mid)
    - commission: per-unit fixed fee
    - market impact: Almgren-Chriss reduced form ~ x + x^2 in (qty/ADV)
    """
    abs_qty = abs(abs_qty)
    if abs_qty == 0:
        return 0.0
    spread_cost = abs_qty * multiplier * mid_price * half_spread_pct
    commission = abs_qty * commission_per_unit
    if adv and adv > 0:
        x = min(abs_qty / adv, 1.0)  # cap participation ratio to avoid overflow
        impact = mid_price * multiplier * abs_qty * (eta_perm * x + eta_temp * x * x)
    else:
        impact = 0.0
    return float(spread_cost + commission + impact)
