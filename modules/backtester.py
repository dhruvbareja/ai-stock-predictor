import pandas as pd
import numpy as np

def run_backtest(df, strategy="MA", initial_capital=100000.0, commission=20.0, slippage=0.001):
    cash        = initial_capital
    shares_held = 0
    position    = 0
    trade_log   = []
    dates            = []
    portfolio_values = []
    cash_values      = []

    for i, row in df.iterrows():
        date  = row["Date"]
        close = float(row["Close"])

        if strategy == "MA":
            signal = row["Position"]
        else:
            signal = row["Signal"]

        if signal == 1.0 and position == 0:
            buy_price     = close * (1 + slippage)
            shares_to_buy = int(cash / buy_price)
            if shares_to_buy > 0:
                total_cost  = (shares_to_buy * buy_price) + commission
                cash       -= total_cost
                shares_held = shares_to_buy
                position    = 1
                trade_log.append({
                    "Date"       : date,
                    "Action"     : "BUY",
                    "Price"      : round(buy_price, 2),
                    "Shares"     : shares_to_buy,
                    "Cost"       : round(total_cost, 2),
                    "Cash_Left"  : round(cash, 2),
                    "Profit_Loss": 0.0
                })

        elif signal == -1.0 and position == 1:
            sell_price   = close * (1 - slippage)
            sale_revenue = (shares_held * sell_price) - commission
            last_buy     = next((t for t in reversed(trade_log) if t["Action"] == "BUY"), None)
            profit_loss  = sale_revenue - last_buy["Cost"] if last_buy else 0.0
            cash        += sale_revenue
            trade_log.append({
                "Date"       : date,
                "Action"     : "SELL",
                "Price"      : round(sell_price, 2),
                "Shares"     : shares_held,
                "Cost"       : round(sale_revenue, 2),
                "Cash_Left"  : round(cash, 2),
                "Profit_Loss": round(profit_loss, 2)
            })
            shares_held = 0
            position    = 0

        current_value = cash + (shares_held * close)
        dates.append(date)
        portfolio_values.append(round(current_value, 2))
        cash_values.append(round(cash, 2))

    if shares_held > 0 and len(df) > 0:
        final_price           = float(df.iloc[-1]["Close"])
        cash                 += (shares_held * final_price) - commission
        portfolio_values[-1]  = round(cash, 2)

    trades_df    = pd.DataFrame(trade_log)
    portfolio_df = pd.DataFrame({
        "Date"           : dates,
        "Portfolio_Value": portfolio_values,
        "Cash"           : cash_values
    })

    start_price = float(df.iloc[0]["Close"])
    end_price   = float(df.iloc[-1]["Close"])
    bh_shares   = int(initial_capital / start_price)
    bh_final    = bh_shares * end_price
    bh_return   = ((bh_final - initial_capital) / initial_capital) * 100

    final_value   = portfolio_values[-1] if portfolio_values else initial_capital
    total_return  = ((final_value - initial_capital) / initial_capital) * 100

    port_series     = pd.Series(portfolio_values)
    daily_returns   = port_series.pct_change().dropna()
    risk_free_daily = 0.06 / 252

    if daily_returns.std() != 0:
        sharpe = ((daily_returns.mean() - risk_free_daily) / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    rolling_max  = port_series.cummax()
    drawdown     = (port_series - rolling_max) / rolling_max
    max_drawdown = drawdown.min() * 100
    volatility   = daily_returns.std() * np.sqrt(252) * 100

    if not trades_df.empty:
        sell_trades = trades_df[trades_df["Action"] == "SELL"]
        winning     = sell_trades[sell_trades["Profit_Loss"] > 0]
        win_rate    = (len(winning) / len(sell_trades) * 100) if len(sell_trades) > 0 else 0
        total_trades = len(sell_trades)
    else:
        win_rate     = 0
        total_trades = 0

    metrics = {
        "Initial Capital"    : initial_capital,
        "Final Value"        : round(final_value, 2),
        "Total Return %"     : round(total_return, 2),
        "Buy & Hold Return %": round(bh_return, 2),
        "Sharpe Ratio"       : round(sharpe, 2),
        "Max Drawdown %"     : round(max_drawdown, 2),
        "Volatility %"       : round(volatility, 2),
        "Total Trades"       : total_trades,
        "Win Rate %"         : round(win_rate, 2)
    }

    return {
        "trades_df"   : trades_df,
        "portfolio_df": portfolio_df,
        "metrics"     : metrics
    }
