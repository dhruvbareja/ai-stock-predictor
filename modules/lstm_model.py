import numpy as np
import pandas as pd
import feedparser
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import yfinance as yf
from tensorflow.keras.models import load_model
import pickle
import nltk

# Ensure VADER lexicon is downloaded quietly
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

def get_live_news_sentiment(ticker):
    """Scrapes recent Yahoo Finance RSS headlines for the stock and returns a VADER sentiment score."""
    sia = SentimentIntensityAnalyzer()
    search_ticker = ticker.replace('.NS', '') if '.NS' in ticker else ticker
    rss_url = f'https://feeds.finance.yahoo.com/rss/2.0/headline?s={search_ticker}'
    
    feed = feedparser.parse(rss_url)
    if not feed.entries:
        return 0.0 
        
    total_sentiment = 0
    for entry in feed.entries:
        total_sentiment += sia.polarity_scores(entry.title)['compound']
        
    return total_sentiment / len(feed.entries)

def get_live_prediction(ticker):
    """Fetches the last 100 days of data, processes features, and predicts tomorrow's movement."""
    # 1. Fetch recent data (need enough buffer for 30-day MA and 60-day sequence)
    raw = yf.download(ticker, period="6mo", progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    
    # 2. Calculate the exactly 11 features used in training
    data = raw.copy()
    data['Return']      = data['Close'].pct_change()
    data['Price_Range'] = data['High'] - data['Low']
    data['Short_MA']    = data['Close'].rolling(10).mean()
    data['Long_MA']     = data['Close'].rolling(30).mean()
    data['MA_Cross']    = data['Short_MA'] - data['Long_MA']
    
    delta = data['Close'].diff()
    gain = delta.clip(lower=0)
    loss = delta.clip(upper=0).abs()
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    data['RSI'] = 100 - (100 / (1 + (avg_gain / avg_loss)))
    
    data['Momentum']    = data['Close'] - data['Close'].shift(5)
    data['Vol_MA']      = data['Volume'].rolling(10).mean()
    data['Vol_Change']  = data['Volume'].pct_change()
    
    # Fetch real-time live news sentiment
    live_sentiment = get_live_news_sentiment(ticker)
    data['Sentiment'] = live_sentiment
    
    data.dropna(inplace=True)
    
    feature_cols = ['Close', 'Return', 'Price_Range', 'Short_MA', 'Long_MA', 
                    'MA_Cross', 'RSI', 'Momentum', 'Vol_MA', 'Vol_Change', 'Sentiment']
    
    # 3. Load Model and Scaler
    model = load_model('models/lstm_stock_model.keras')
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    # 4. Scale and prep the final 60 days
    recent_data = data[feature_cols].tail(60)
    scaled_data = scaler.transform(recent_data)
    
    # Reshape for LSTM: (1 sample, 60 timesteps, 11 features)
    X_live = np.array([scaled_data])
    
    # 5. Predict
    pred_prob = model.predict(X_live, verbose=0)[0][0]
    
    direction = "UP" if pred_prob >= 0.5 else "DOWN"
    if pred_prob >= 0.60:
        signal = "BUY"
    elif pred_prob <= 0.40:
        signal = "SELL"
    else:
        signal = "HOLD"
        
    return {
        'probability': round(pred_prob * 100, 2),
        'direction': direction,
        'signal': signal,
        'sentiment': round(live_sentiment, 3),
        'current_price': round(data['Close'].iloc[-1], 2)
    }
def get_live_news_sentiment(ticker):
    """Scrapes recent news headlines using yfinance and returns a VADER sentiment score."""
    sia = SentimentIntensityAnalyzer()
    try:
        # yfinance has a built-in news fetcher that bypasses RSS blocks!
        stock = yf.Ticker(ticker)
        news = stock.news
        
        if not news:
            return 0.0 
            
        total_sentiment = 0
        valid_articles = 0
        
        for article in news:
            title = article.get('title', '')
            if title:
                total_sentiment += sia.polarity_scores(title)['compound']
                valid_articles += 1
                
        if valid_articles == 0:
            return 0.0
            
        return total_sentiment / valid_articles
        
    except Exception as e:
        print(f"News scraping failed: {e}")
        return 0.0

def get_live_prediction(ticker):
    """Fetches the last 100 days of data, processes features, and predicts tomorrow's movement."""
    raw = yf.download(ticker, period="6mo", progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    
    data = raw.copy()
    data['Return']      = data['Close'].pct_change()
    data['Price_Range'] = data['High'] - data['Low']
    data['Short_MA']    = data['Close'].rolling(10).mean()
    data['Long_MA']     = data['Close'].rolling(30).mean()
    data['MA_Cross']    = data['Short_MA'] - data['Long_MA']
    
    delta = data['Close'].diff()
    gain = delta.clip(lower=0)
    loss = delta.clip(upper=0).abs()
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    data['RSI'] = 100 - (100 / (1 + (avg_gain / avg_loss)))
    
    data['Momentum']    = data['Close'] - data['Close'].shift(5)
    data['Vol_MA']      = data['Volume'].rolling(10).mean()
    data['Vol_Change']  = data['Volume'].pct_change()
    
    # Fetch real-time live news sentiment (Using our new yfinance method)
    live_sentiment = get_live_news_sentiment(ticker)
    data['Sentiment'] = live_sentiment
    
    # --- CRITICAL FIX: Clean up Infinity values before dropping NaNs ---
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)
    
    feature_cols = ['Close', 'Return', 'Price_Range', 'Short_MA', 'Long_MA', 
                    'MA_Cross', 'RSI', 'Momentum', 'Vol_MA', 'Vol_Change', 'Sentiment']
    
    model = load_model('models/lstm_stock_model.keras')
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    recent_data = data[feature_cols].tail(60)
    scaled_data = scaler.transform(recent_data)
    
    X_live = np.array([scaled_data])
    
    pred_prob = model.predict(X_live, verbose=0)[0][0]
    
    direction = "UP" if pred_prob >= 0.5 else "DOWN"
    if pred_prob >= 0.60:
        signal = "BUY"
    elif pred_prob <= 0.40:
        signal = "SELL"
    else:
        signal = "HOLD"
        
    return {
        'probability': round(pred_prob * 100, 2),
        'direction': direction,
        'signal': signal,
        'sentiment': round(live_sentiment, 3), # This will no longer be stuck at 0.0!
        'current_price': round(data['Close'].iloc[-1], 2)
    }