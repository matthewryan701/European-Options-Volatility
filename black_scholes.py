import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

# C = Call Price, S = current price, K = strike price, T = time to expiry
# r = risk-free rate, sigma = volatility, q = dividend yield

# C = S * e^(-qT) * N(d1) - K * e^(-rT) * N(d2)
# N(d2) = probability option finishes in the money
# d1 = (ln(S/K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
# d2 = d1 - sigma * sqrt(T)

# Finding d1 and d2
def d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = ((np.log(S/K) + (r - q + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T)))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

# Finding Black-Scholes price
def bs_price(S, K, T, r, sigma, q=0.0, option_type='call'):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option_type == 'call':
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

# Finding implied volatility from Black-Sholes price using bisection (binary search)
def implied_vol(price, S, K, T, r, q=0.0, option_type='call'):
    def f(sigma):
        return bs_price(S, K, T, r, sigma, q, option_type) - price
    try:
        return brentq(f, 1e-6, 5.0)
    except ValueError:
        return np.nan