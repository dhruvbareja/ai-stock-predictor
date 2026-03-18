import pandas as pd

def compare_strategies(ma_metrics, rsi_metrics):
    return pd.DataFrame({'Metric': list(ma_metrics.keys()), 'MA Strategy': list(ma_metrics.values()), 'RSI Strategy': list(rsi_metrics.values())})

def format_metrics_for_display(metrics):
    return {'Initial Capital': str(metrics['Initial Capital']), 'Final Value': str(metrics['Final Value']), 'Total Return': str(metrics['Total Return %']), 'Sharpe Ratio': str(metrics['Sharpe Ratio']), 'Max Drawdown': str(metrics['Max Drawdown %']), 'Volatility': str(metrics['Volatility %']), 'Total Trades': str(metrics['Total Trades']), 'Win Rate': str(metrics['Win Rate %'])}

def get_portfolio_summary(backtest_result):
    m = backtest_result['metrics']
    comp = 'beat' if m['Total Return %'] > m['Buy & Hold Return %'] else 'underperformed'
