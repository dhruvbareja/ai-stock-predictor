# test_modules.py
# Run this from terminal with: python test_modules.py

from modules.data_collector import fetch_stock_data
from modules.strategies import moving_average_strategy, rsi_strategy, get_signals

print("--- Testing Data Collector ---")
data = fetch_stock_data("AAPL", "2020-01-01", "2024-01-01")
print(f"Rows downloaded: {len(data)}")
print(data.head(3))

print("\n--- Testing Moving Average Strategy ---")
ma_result = moving_average_strategy(data, short_window=20, long_window=50)
buy, sell = get_signals(ma_result, strategy="MA")
print(f"BUY signals : {len(buy)}")
print(f"SELL signals: {len(sell)}")

print("\n--- Testing RSI Strategy ---")
rsi_result = rsi_strategy(data, rsi_period=14, oversold=30, overbought=70)
buy2, sell2 = get_signals(rsi_result, strategy="RSI")
print(f"BUY signals : {len(buy2)}")
print(f"SELL signals: {len(sell2)}")

print("\nAll tests passed!")