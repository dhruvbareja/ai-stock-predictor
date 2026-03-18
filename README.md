📈 AI-Driven Stock Trading Strategy Simulator
An advanced financial forecasting engine that combines Deep Learning (LSTM) with Natural Language Processing (NLP) to predict stock market movements. This project was developed as part of a B.Tech Information Technology curriculum at Manipal University Jaipur.

🚀 Overview
Unlike traditional trading bots that rely solely on price data, this simulator utilizes a Multi-Modal AI approach. It analyzes 10 years of historical Indian financial news (over 600,000 headlines) alongside technical indicators to understand how market sentiment drives price action.

Key Features:
Deep Learning Engine: Utilizes a Bidirectional LSTM (Long Short-Term Memory) network to capture long-term dependencies in time-series data.

Sentiment Analysis: Integrated NLTK VADER engine to quantify live news sentiment from Yahoo Finance.

Technical Indicators: Automatically calculates 11 features including RSI, MACD Crosses, Momentum, and Volatility.

Live Dashboard: A real-time Streamlit interface for instant forecasting and signal generation (BUY/SELL/HOLD).

🏗️ System Architecture
The system follows a modular pipeline:

Data Acquisition: Real-time price data via yfinance API.

Sentiment Pipeline: Scrapes live headlines and processes text via VADER NLP.

Feature Engineering: Normalizes 11 distinct technical and sentimental features using MinMaxScaler.

Inference: The pre-trained .keras model generates a probability distribution for the next trading day.

Risk Management: A 60% confidence threshold is applied to filter out high-noise signals.

📊 Model Performance
Training Data: 2015 – 2024 (Reliance Industries Ltd - RELIANCE.NS).

NLP Dataset: Combined 600,000+ headlines from Economic Times, MoneyControl, and Mint.

Test Accuracy: ~51.5% on strictly unseen future data (consistent with professional quantitative finance benchmarks).

🛠️ Tech Stack
Language: Python 3.11

Frameworks: TensorFlow/Keras, Streamlit

Libraries: Pandas, NumPy, Scikit-Learn, NLTK, YFinance

Deployment: GitHub & Local Environment (Optimized for Apple Silicon M1/M2)

🚦 How to Run
Clone the Repository:

Bash
git clone https://github.com/dhruvbareja/ai-stock-predictor.git
cd ai-stock-predictor
Install Dependencies:

Bash
pip install -r requirements.txt
Launch the Dashboard:

Bash
streamlit run app.py
👨‍💻 Author
Dhruv Bareja Final Year B.Tech IT Student
