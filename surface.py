import pandas as pd
import matplotlib.pyplot as plt
from black_scholes import bs_price
from derive_iv import implied_vol
from data import df, options

def add_iv(options, index_df, q=0.0):
    S = index_df['Close'].iloc[-1]
    r = index_df['rate'].iloc[-1] / 100
    r = pd.to_numeric(r)
    today = pd.to_datetime(index_df['Date'].iloc[-1]).tz_localize(None)
    print(S, r, today)

    df = options.reset_index()
    df['expiry'] = pd.to_datetime(df['expiry'])
    df['mid'] = (df['bid'] + df['ask']) / 2
    df['T'] = (df['expiry'] - today).dt.days / 365
    df['moneyness'] = df['strike'] / S 

    otm = ((df['type'] == 'put') & (df['strike'] < S)) | ((df['type'] == 'call') & (df['strike'] >= S))

    df['spread'] = (df['ask'] - df['bid']) / df['mid']
    df = df[otm & (df['bid'] > 0) & (df['openInterest'] > 0) & (df['spread'] < 0.5)].copy()

    df['iv'] = [implied_vol(p, S, K, T, r, q, t)
                for p, K, T, t in zip(df['mid'], df['strike'], df['T'], df['type'])]
    return df.dropna(subset=['iv'])

def plot_surface(df):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_trisurf(df['moneyness'], df['T'], df['iv'], cmap='viridis')
    ax.set_xlabel('Moneyness (K/S)')
    ax.set_ylabel('Time to expiry (years)')
    ax.set_zlabel('Implied volatility')
    plt.show()

plot_surface(add_iv(options, df))