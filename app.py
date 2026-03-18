import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from modules.data_collector import fetch_stock_data, get_closing_prices
from modules.strategies import moving_average_strategy, rsi_strategy, get_signals
from modules.backtester import run_backtest
from modules.metrics import compare_strategies, get_portfolio_summary, format_metrics_for_display
from modules.portfolio import run_portfolio_optimization

st.set_page_config(layout="wide", page_title="Stock Strategy Simulator", page_icon="📈")
st.title("📈 AI-Driven Stock Trading Strategy Simulator")
st.markdown("Backtest trading strategies and optimize your portfolio using real market data.")

tab1, tab2, tab3 = st.tabs(["Strategy Backtest", "Portfolio Optimization", "AI Prediction"])


# ═══════════════════════════════════════════════════
# TAB 1 — STRATEGY BACKTEST
# ═══════════════════════════════════════════════════
with tab1:
    st.sidebar.header("Backtest Settings")
    
    # --- UPGRADED MARKET SELECTOR ---
    market_choice = st.sidebar.radio("Select Market", ["Indian Market (NSE)", "US Market"])
    
    if market_choice == "Indian Market (NSE)":
        popular_indian_stocks = [
            "^NSEI",         # Nifty 50 Index
            "RELIANCE.NS",   # Reliance Industries
            "TCS.NS",        # Tata Consultancy Services
            "HDFCBANK.NS",   # HDFC Bank
            "INFY.NS",       # Infosys
            "ICICIBANK.NS",  # ICICI Bank
            "SBIN.NS",       # State Bank of India
            "ITC.NS",        # ITC Limited
            "LT.NS",         # Larsen & Toubro
            "BHARTIARTL.NS", # Bharti Airtel
            "BAJFINANCE.NS", # Bajaj Finance
            "HINDUNILVR.NS", # Hindustan Unilever
            "TATAMOTORS.NS"  # Tata Motors
        ]
        selected_nifty = st.sidebar.selectbox(
            "Select Nifty Stock or Index", 
            popular_indian_stocks,
            help="^NSEI represents the overall Nifty 50 Index."
        )
        # Allow users to manually type other NSE stocks if it's not in the dropdown
        custom_ticker = st.sidebar.text_input("Or type custom NSE ticker (without .NS):")
        
        # If they typed a custom ticker, use that. Otherwise, use the dropdown selection.
        if custom_ticker:
            ticker = f"{custom_ticker.strip().upper()}.NS"
        else:
            ticker = selected_nifty
            
    else:
        # Standard US Market input
        ticker = st.sidebar.text_input("Stock Ticker", value="AAPL", help="e.g., AAPL, MSFT, TSLA")
    # --------------------------------
    
    start    = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
    end      = st.sidebar.date_input("End Date",   value=pd.to_datetime("2024-01-01"))
    strategy = st.sidebar.selectbox("Strategy", ["Moving Average", "RSI"])
    capital  = st.sidebar.number_input("Initial Capital ($)", value=100000, step=10000)
    
    st.sidebar.markdown("---")
    if strategy == "Moving Average":
        short_w = st.sidebar.slider("Short MA Window", 5, 50, 20)
        long_w  = st.sidebar.slider("Long MA Window", 20, 200, 50)
    else:
        rsi_period  = st.sidebar.slider("RSI Period", 5, 30, 14)
        oversold    = st.sidebar.slider("Oversold Level", 10, 40, 30)
        overbought  = st.sidebar.slider("Overbought Level", 60, 90, 70)

    run_btn = st.sidebar.button("Run Backtest", type="primary", use_container_width=True)

    if run_btn:
        with st.spinner(f"Downloading data for {ticker} and running backtest..."):
            try:
                data = fetch_stock_data(ticker, str(start), str(end))
                if strategy == "Moving Average":
                    result  = moving_average_strategy(data, short_w, long_w)
                    bt      = run_backtest(result, strategy="MA", initial_capital=capital)
                    buy_sig, sell_sig = get_signals(result, "MA")
                else:
                    result  = rsi_strategy(data, rsi_period, oversold, overbought)
                    bt      = run_backtest(result, strategy="RSI", initial_capital=capital)
                    buy_sig, sell_sig = get_signals(result, "RSI")

                m = bt["metrics"]

                st.subheader("Performance Summary")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Return",   f"{m['Total Return %']}%", delta=f"{round(m['Total Return %'] - m['Buy & Hold Return %'], 2)}% vs Buy & Hold")
                c2.metric("Sharpe Ratio",   str(m["Sharpe Ratio"]))
                c3.metric("Max Drawdown",   f"{m['Max Drawdown %']}%")
                c4.metric("Win Rate",       f"{m['Win Rate %']}%")
                c5, c6, c7, c8 = st.columns(4)
                
                # Dynamic currency symbol based on market
                currency = "₹" if market_choice == "Indian Market (NSE)" else "$"
                
                c5.metric("Final Value",    f"{currency}{m['Final Value']:,.0f}")
                c6.metric("Buy & Hold",     f"{m['Buy & Hold Return %']}%")
                c7.metric("Volatility",     f"{m['Volatility %']}%")
                c8.metric("Total Trades",   str(m["Total Trades"]))

                st.markdown("---")
                st.subheader(f"{ticker} — Price Chart with Buy/Sell Signals")
                fig1, ax1 = plt.subplots(figsize=(14, 5))
                ax1.plot(result["Date"], result["Close"], color="#1f77b4", linewidth=1.2, label="Close Price", zorder=1)
                if strategy == "Moving Average":
                    ax1.plot(result["Date"], result["Short_MA"], color="orange", linewidth=1, linestyle="--", label=f"Short MA ({short_w})")
                    ax1.plot(result["Date"], result["Long_MA"],  color="purple", linewidth=1, linestyle="--", label=f"Long MA ({long_w})")
                if len(buy_sig) > 0:
                    ax1.scatter(buy_sig["Date"],  buy_sig["Close"],  marker="^", color="green", s=80, label="Buy Signal",  zorder=5)
                if len(sell_sig) > 0:
                    ax1.scatter(sell_sig["Date"], sell_sig["Close"], marker="v", color="red",   s=80, label="Sell Signal", zorder=5)
                ax1.set_ylabel(f"Price ({currency})")
                ax1.legend(loc="upper left", fontsize=9)
                ax1.grid(True, alpha=0.3)
                ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
                plt.xticks(rotation=30)
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close()

                col_left, col_right = st.columns(2)
                with col_left:
                    st.subheader("Portfolio Value Over Time")
                    port_df = bt["portfolio_df"]
                    fig2, ax2 = plt.subplots(figsize=(7, 4))
                    ax2.plot(port_df["Date"], port_df["Portfolio_Value"], color="green", linewidth=1.5, label="Strategy")
                    ax2.axhline(y=capital, color="gray", linestyle="--", linewidth=1, label="Initial Capital")
                    ax2.set_ylabel(f"Portfolio Value ({currency})")
                    ax2.legend(fontsize=9)
                    ax2.grid(True, alpha=0.3)
                    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
                    plt.xticks(rotation=30)
                    plt.tight_layout()
                    st.pyplot(fig2)
                    plt.close()

                with col_right:
                    if strategy == "RSI":
                        st.subheader("RSI Indicator")
                        fig3, ax3 = plt.subplots(figsize=(7, 4))
                        ax3.plot(result["Date"], result["RSI"], color="purple", linewidth=1.2, label="RSI")
                        ax3.axhline(y=overbought, color="red",   linestyle="--", linewidth=1, label=f"Overbought ({overbought})")
                        ax3.axhline(y=oversold,   color="green", linestyle="--", linewidth=1, label=f"Oversold ({oversold})")
                        ax3.fill_between(result["Date"], result["RSI"], overbought, where=(result["RSI"] > overbought), alpha=0.2, color="red")
                        ax3.fill_between(result["Date"], result["RSI"], oversold,   where=(result["RSI"] < oversold),   alpha=0.2, color="green")
                        ax3.set_ylabel("RSI")
                        ax3.set_ylim(0, 100)
                        ax3.legend(fontsize=9)
                        ax3.grid(True, alpha=0.3)
                        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
                        plt.xticks(rotation=30)
                        plt.tight_layout()
                        st.pyplot(fig3)
                        plt.close()
                    else:
                        st.subheader("Strategy vs Buy & Hold")
                        fig3, ax3 = plt.subplots(figsize=(7, 4))
                        port_vals = bt["portfolio_df"]["Portfolio_Value"].values
                        strat_ret = (port_vals / capital - 1) * 100
                        bh_ret    = (result["Close"].values / float(result["Close"].iloc[0]) - 1) * 100
                        ax3.plot(result["Date"], strat_ret, color="green", linewidth=1.5, label="Strategy Return %")
                        ax3.plot(result["Date"], bh_ret,    color="blue",  linewidth=1.5, linestyle="--", label="Buy & Hold %")
                        ax3.axhline(y=0, color="gray", linewidth=0.8)
                        ax3.set_ylabel("Return %")
                        ax3.legend(fontsize=9)
                        ax3.grid(True, alpha=0.3)
                        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
                        plt.xticks(rotation=30)
                        plt.tight_layout()
                        st.pyplot(fig3)
                        plt.close()

                st.markdown("---")
                st.subheader("Trade Log")
                if not bt["trades_df"].empty:
                    def color_action(val):
                        return "color: green" if val == "BUY" else "color: red"
                    def color_pl(val):
                        try:
                            return "color: green" if float(val) >= 0 else "color: red"
                        except:
                            return ""
                    styled = bt["trades_df"].style.applymap(color_action, subset=["Action"]).applymap(color_pl, subset=["Profit_Loss"])
                    st.dataframe(styled, use_container_width=True)
                else:
                    st.info("No trades executed for this range.")

            except Exception as e:
                st.error(str(e))
                # ADD THIS ELSE BLOCK HERE
    else:
        st.info("👈 Please set your parameters in the sidebar and click **'Run Backtest'** to view the strategy performance, charts, and trade log.")




# ═══════════════════════════════════════════════════
# TAB 2 — PORTFOLIO OPTIMIZATION
# ═══════════════════════════════════════════════════
with tab2:
    st.subheader("Portfolio Optimization using Modern Portfolio Theory")
    col1, col2 = st.columns([2, 1])
    with col1:
        tickers_input = st.text_input("Stock Tickers (comma separated)", value="AAPL, TSLA, MSFT, GOOGL")
    with col2:
        num_port = st.slider("Simulated Portfolios", 1000, 10000, 5000, step=500)
    p_start = st.date_input("Start Date ", value=pd.to_datetime("2020-01-01"), key="p_start")
    p_end   = st.date_input("End Date ",   value=pd.to_datetime("2024-01-01"), key="p_end")

    if st.button("Run Optimization", type="primary"):
        tickers_list = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        if len(tickers_list) < 2:
            st.error("Please enter at least 2 tickers.")
        else:
            with st.spinner("Running Monte Carlo simulation..."):
                try:
                    opt  = run_portfolio_optimization(tickers_list, str(p_start), str(p_end), num_port)
                    best = opt["best_portfolio"]
                    res  = opt["results_df"]
                    wts  = opt["weights_df"]

                    st.subheader("Optimal Portfolio (Highest Sharpe Ratio)")
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Expected Annual Return", f"{best['Return %']}%")
                    k2.metric("Expected Volatility",    f"{best['Volatility %']}%")
                    k3.metric("Sharpe Ratio",           str(best["Sharpe Ratio"]))

                    st.markdown("---")
                    chart_col, weight_col = st.columns(2)
                    with chart_col:
                        st.subheader("Efficient Frontier")
                        fig4, ax4 = plt.subplots(figsize=(7, 5))
                        sc = ax4.scatter(res["Volatility %"], res["Return %"], c=res["Sharpe Ratio"], cmap="viridis", alpha=0.5, s=8)
                        plt.colorbar(sc, ax=ax4, label="Sharpe Ratio")
                        ax4.scatter(best["Volatility %"], best["Return %"], color="red", s=150, zorder=5, marker="*", label="Optimal Portfolio")
                        ax4.set_xlabel("Volatility (Risk) %")
                        ax4.set_ylabel("Expected Return %")
                        ax4.legend()
                        ax4.grid(True, alpha=0.3)
                        plt.tight_layout()
                        st.pyplot(fig4)
                        plt.close()

                    with weight_col:
                        st.subheader("Optimal Capital Allocation")
                        fig5, ax5 = plt.subplots(figsize=(6, 5))
                        colors = plt.cm.Set3.colors[:len(tickers_list)]
                        ax5.pie(wts["Weight %"], labels=wts["Ticker"], autopct="%1.1f%%", colors=colors, startangle=90, pctdistance=0.8)
                        ax5.set_title("Portfolio Weights", fontsize=13)
                        plt.tight_layout()
                        st.pyplot(fig5)
                        plt.close()

                    st.subheader("Recommended Allocation")
                    st.dataframe(wts, use_container_width=True)

                except Exception as e:
                    st.error(str(e))



# ═══════════════════════════════════════════════════
# TAB 3 — AI PREDICTION (LSTM)
# ═══════════════════════════════════════════════════
with tab3:
    st.subheader("🤖 Live AI Prediction Engine")
    st.markdown("This engine uses a pre-trained Bidirectional LSTM model and live VADER news sentiment analysis to predict tomorrow's price movement.")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        ai_ticker = st.text_input("Enter Ticker for Live Prediction", value="RELIANCE.NS", key="ai_ticker_input")
        predict_btn = st.button("Generate AI Forecast", type="primary", use_container_width=True)

    if predict_btn:
        with st.spinner(f"Scraping live news and running Neural Network for {ai_ticker}..."):
            try:
                # THIS IS THE FIX: Importing the new function instead of train_lstm
                from modules.lstm_model import get_live_prediction
                result = get_live_prediction(ai_ticker)
                
                st.markdown("---")
                sig_color = "green" if result['signal'] == 'BUY' else "red" if result['signal'] == 'SELL' else "gray"
                
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current Price", f"₹{result['current_price']}" if ".NS" in ai_ticker else f"${result['current_price']}")
                
                c2.markdown(f"### AI Signal: <span style='color:{sig_color}'>{result['signal']}</span>", unsafe_allow_html=True)
                
                c3.metric("Forecast Direction", result['direction'])
                c4.metric("Live News Sentiment", result['sentiment'], 
                          help="-1 is very negative, 0 is neutral, +1 is very positive")
                
                st.progress(result['probability'] / 100)
                st.caption(f"Confidence of UP movement: **{result['probability']}%** (Thresholds: >60% BUY, <40% SELL)")
                
                st.info("💡 **How it works:** The model analyzes the last 60 trading days of 11 distinct technical features (like RSI, Momentum, and Moving Average Crosses) alongside today's live web-scraped news sentiment to generate this forecast.")
                
            except FileNotFoundError:
                st.error("Model files not found! Please make sure your 'models' folder contains lstm_stock_model.keras and scaler.pkl.")
            except ImportError as e:
                st.error(f"Import Error: {e}. Make sure you updated modules/lstm_model.py!")
            except Exception as e:
                import traceback
                st.error(f"An error occurred: {str(e)}")
                st.code(traceback.format_exc())