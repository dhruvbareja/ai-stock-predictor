import yfinance as yf
import pandas as pd

def fetch_stock_data(ticker, start, end):
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data found for ticker {ticker}")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data[["Open", "High", "Low", "Close", "Volume"]]
    data.dropna(inplace=True)
    data.reset_index(inplace=True)
    data.rename(columns={"index": "Date", "Datetime": "Date"}, inplace=True)
    return data

def fetch_multiple_stocks(tickers, start, end):
    stock_data = {}
    for ticker in tickers:
        try:
            df = fetch_stock_data(ticker, start, end)
            stock_data[ticker] = df
            print(f"Downloaded {len(df)} rows for {ticker}")
        except ValueError as e:
            print(f"Skipped {ticker}: {e}")
    return stock_data

def get_closing_prices(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
    closing = raw["Close"]
    closing.dropna(inplace=True)
    return closing
