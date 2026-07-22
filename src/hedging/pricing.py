"""Black-Scholes-Merton pricing and analytic Greeks (practitioner standard)."""
import math
from scipy.stats import norm


def norm_cdf(x):
    return float(norm.cdf(x))


def norm_pdf(x):
    return float(norm.pdf(x))


def bsm_price(S, K, T, r, q, sigma, option_type="call"):
    """BSM price for a European option. sigma is total volatility (not %)."""
    if T <= 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    sigma = max(sigma, 1e-12)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def bsm_greeks(S, K, T, r, q, sigma, option_type="call"):
    """Delta, Gamma, Vega (per 1.0 vol), Theta, Rho."""
    if T <= 0:
        delta = 1.0 if (option_type == "call" and S > K) or (option_type == "put" and S < K) else 0.0
        return dict(delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)
    sigma = max(sigma, 1e-12)
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    nd1 = norm.pdf(d1)
    if option_type == "call":
        delta = math.exp(-q * T) * norm.cdf(d1)
        rho = K * T * math.exp(-r * T) * norm.cdf(d2)
        theta = (-S * math.exp(-q * T) * nd1 * sigma) / (2 * sqrtT) \
                - r * K * math.exp(-r * T) * norm.cdf(d2) \
                + q * S * math.exp(-q * T) * norm.cdf(d1)
    else:
        delta = math.exp(-q * T) * (norm.cdf(d1) - 1)
        rho = -K * T * math.exp(-r * T) * norm.cdf(-d2)
        theta = (-S * math.exp(-q * T) * nd1 * sigma) / (2 * sqrtT) \
                + r * K * math.exp(-r * T) * norm.cdf(-d2) \
                - q * S * math.exp(-q * T) * norm.cdf(-d1)
    gamma = math.exp(-q * T) * nd1 / (S * sigma * sqrtT)
    vega = S * math.exp(-q * T) * nd1 * sqrtT  # per 1.0 change in sigma
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
