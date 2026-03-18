import pandas as pd
import numpy as np

def moving_average_strategy(data, short_window=20, long_window=50):
    df = data.copy()
    df["Short_MA"] = df["Close"].rolling(window=short_window).mean()
    df["Long_MA"]  = df["Close"].rolling(window=long_window).mean()
    df["Signal"]   = np.where(df["Short_MA"] > df["Long_MA"], 1.0, 0.0)
    df["Position"] = df["Signal"].diff()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def rsi_strategy(data, rsi_period=14, oversold=30, overbought=70):
    df = data.copy()
    delta    = df["Close"].diff()
    gain     = delta.clip(lower=0)
    loss     = delta.clip(upper=0).abs()
    avg_gain = gain.ewm(com=rsi_period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=rsi_period - 1, adjust=False).mean()
    rs       = avg_gain / avg_loss
    df["RSI"]    = 100 - (100 / (1 + rs))
    df["Signal"] = 0.0
    df.loc[df["RSI"] < oversold,   "Signal"] =  1.0
    df.loc[df["RSI"] > overbought, "Signal"] = -1.0
    df["Position"] = df["Signal"].diff()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def get_signals(df, strategy="MA"):
    if strategy == "MA":
        buy_signals  = df[df["Position"] ==  1.0]
        sell_signals = df[df["Position"] == -1.0]
    elif strategy == "RSI":
        buy_signals  = df[df["Signal"] ==  1.0]
        sell_signals = df[df["Signal"] == -1.0]
    return buy_signals, sell_signals
