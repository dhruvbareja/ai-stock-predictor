import numpy as np
import pandas as pd
from modules.data_collector import get_closing_prices

def run_portfolio_optimization(tickers, start, end, num_portfolios=5000):
    closing = get_closing_prices(tickers, start, end)
    daily_returns = closing.pct_change().dropna()
    mean_returns = daily_returns.mean() * 252
    cov_matrix = daily_returns.cov() * 252
    num_stocks = len(tickers)
    all_returns = np.zeros(num_portfolios)
    all_volatility = np.zeros(num_portfolios)
    all_sharpe = np.zeros(num_portfolios)
    all_weights = np.zeros((num_portfolios, num_stocks))
    for i in range(num_portfolios):
        w = np.random.random(num_stocks)
        w = w / np.sum(w)
        all_weights[i] = w
    return {'results_df': results_df, 'best_portfolio': best_portfolio, 'weights_df': weights_df, 'closing_prices': closing, 'daily_returns': daily_returns}
