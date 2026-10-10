import pandas as pd
import yfinance as yf
from fredapi import Fred
import matplotlib.pyplot as plt
import datetime

# Downloading SPX daily price from yfinance
spx = yf.download('^GSPC', '2026-01-01', pd.Timestamp.today())
spx.columns = spx.columns.droplevel(1)

# Downloading daily 3-month Treasury yield from FRED API
series = Fred(api_key='71aecb6dedf49b459fc19a63dced7582').get_series(series_id='DGS3MO')
series.index = pd.to_datetime(series.index)
rate = pd.DataFrame(series, columns=['rate'])
rate['rate'] = series
rate = rate.resample('D').ffill()

# Merging spx and rate into one pandas DataFrame with date index
rate.reset_index(inplace=True)
rate = rate.rename(columns={'index':'Date'})
rate = rate[rate['Date'] >= '2026-01-01']

df = spx.merge(rate, how='left', on='Date')
df = df.ffill()

# Downloading SPX options chain from yfinance
ticker = yf.Ticker('^SPX')
frames = []
for expiry in ticker.options:
    chain = ticker.option_chain(expiry)

    calls = chain.calls.copy()
    calls['type'] = 'call'
    calls['expiry'] = expiry

    puts = chain.puts.copy()
    puts['type'] = 'put'
    puts['expiry'] = expiry

    frames.append(calls)
    frames.append(puts)

options = pd.concat(frames)
options = options.set_index(['expiry', 'strike', 'type']).sort_index()

# Filtering options DataFrame by strike and expiry
# Strike Filter: 80% - 120% of current price for good liquidity
spot = yf.Ticker('^SPX').option_chain(ticker.options[0]).underlying['regularMarketPrice']

lower = spot * 0.8
upper = spot * 1.2

strikes = options.index.get_level_values('strike')

options = options[(strikes >= lower) & (strikes <= upper)]

# Expiry: 1 month - 6 months out to avoid erratic behaviour
today = pd.Timestamp.today().normalize()
min_date = today + pd.Timedelta(days=30)
max_date = today + pd.Timedelta(days=180)

expiries = options.index.get_level_values('expiry')
expiries = pd.to_datetime(expiries)

options = options[(expiries >= min_date) & (expiries <= max_date)]