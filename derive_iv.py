from scipy.optimize import brentq
import numpy as np
from black_scholes import bs_price

# Finding implied volatility from Black-Sholes price using bisection (binary search)
def implied_vol(price, S, K, T, r, q=0.0, option_type='call'):
    def f(sigma):
        return bs_price(S, K, T, r, sigma, q, option_type) - price
    try:
        return brentq(f, 1e-6, 5.0)
    except ValueError:
        return np.nan
