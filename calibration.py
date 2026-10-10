import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad
import yfinance as yf
import pandas as pd
from data import options, df


one_expiry = options.index.get_level_values('expiry').unique()[0]
one_expiry = str(one_expiry)[:10]
spot = yf.Ticker('^SPX').option_chain(yf.Ticker('^SPX').options[0]).underlying['regularMarketPrice']

calibration_set = options.loc[(one_expiry, slice(None), 'call')]
calibration_set = calibration_set[(calibration_set.index >= spot - 500) & (calibration_set.index <= spot + 500)]
calibration_set['mid'] = (calibration_set['bid'] + calibration_set['ask']) / 2

r = 0.04
T_calibration = (pd.Timestamp(one_expiry) - pd.Timestamp.today()).days / 365


def heston_price(kappa, theta, sigma, rho, v0, S0, r, K, T, u_max=100):
    def char_func(u):
        d = np.sqrt((rho * sigma * 1j * u - kappa) ** 2 + sigma ** 2 * (1j * u + u ** 2))
        g = (kappa - rho * sigma * 1j * u - d) / (kappa - rho * sigma * 1j * u + d)
        C = r * 1j * u * T + (kappa * theta / sigma ** 2) * ((kappa - rho * sigma * 1j * u - d) * T - 2 * np.log((1 - g * np.exp(-d * T)) / (1 - g)))
        D = ((kappa - rho * sigma * 1j * u - d) / sigma ** 2) * ((1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)))
        return np.exp(C + D * v0 + 1j * u * np.log(S0))

    def integrand_1(u):
        return np.real(np.exp(-1j * u * np.log(K)) * char_func(u - 1j) / (1j * u * S0 * np.exp(r * T)))

    def integrand_2(u):
        return np.real(np.exp(-1j * u * np.log(K)) * char_func(u) / (1j * u))

    P1 = 0.5 + (1 / np.pi) * quad(integrand_1, 1e-8, u_max)[0]
    P2 = 0.5 + (1 / np.pi) * quad(integrand_2, 1e-8, u_max)[0]

    price = S0 * P1 - K * np.exp(-r * T) * P2

    return price


def objective_function(params):
    kappa, theta, sigma, rho, v0 = params

    error = 0
    for K in calibration_set.index:
        model_price = heston_price(kappa, theta, sigma, rho, v0, spot, r, K, T_calibration)
        error += (model_price - calibration_set.loc[K, 'bid']) ** 2

    return error


initial_guess = [3.0, 0.04, 0.5, -0.7, 0.04]
bounds = [(0.01, 10), (0.001, 1), (0.01, 2), (-0.99, 0.99), (0.001, 1)]

result = minimize(objective_function, initial_guess, bounds=bounds)

kappa, theta, sigma, rho, v0 = result.x


strikes = np.arange(spot - 1000, spot + 1001, 100)
maturities = np.array([0.25, 0.5, 1.0, 1.5, 2.0])

prices = np.zeros((len(maturities), len(strikes)))

for i, T in enumerate(maturities):
    for j, K in enumerate(strikes):
        prices[i, j] = heston_price(kappa, theta, sigma, rho, v0, spot, r, K, T)

print(result.x)
print(result.fun)