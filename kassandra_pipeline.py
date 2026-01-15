import yfinance as yf
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import datetime, timedelta
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

class KassandraEngine:
    def __init__(self, stock_symbol, start_date, end_date):
        self.stock_symbol = stock_symbol
        self.start_date = start_date
        self.end_date = end_date
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.data = None
        
    def fetch_market_data(self):
        print(f"[*] Fetching market data for {self.stock_symbol}...")
        ticker = yf.Ticker(self.stock_symbol)
        start_dt = datetime.strptime(self.start_date, "%Y-%m-%d") - timedelta(days=60)
        df = ticker.history(start=start_dt.strftime("%Y-%m-%d"), end=self.end_date)
        
        if df.empty:
            raise ValueError("No data fetched.")
            
        df = df[['Close', 'Volume']]
        df.reset_index(inplace=True)
        df['Date'] = df['Date'].dt.tz_localize(None)
        self.data = df

    def fetch_live_sentiment(self):
        print(f"[*] Scraping live sentiment for {self.stock_symbol}...")
        url = f"https://news.google.com/rss/search?q={self.stock_symbol}+stock&hl=en-US&gl=US&ceid=US:en"
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.content, features="xml")
            items = soup.findAll('item')
            sentiments = [TextBlob(item.title.text).sentiment.polarity for item in items[:20]]
            return np.mean(sentiments) if sentiments else 0
        except:
            return 0

    def feature_engineering(self, live_sentiment_score=0):
        df = self.data.copy()
        
        # Technical Indicators
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        df['Daily_Return'] = df['Close'].pct_change()
        df['News_Proxy'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
        
        # Inject "Live Sentiment" (Simulated for history, Real for today)
        df['Live_Sentiment'] = 0.0 
        
        df.dropna(inplace=True)
        self.data = df
        
        # REQUIRED SUBMISSION FILE 1: features.csv 
        # This saves the data used for training
        df.to_csv("features.csv", index=False)
        print("[*] Generated Submission File: features.csv")

        return live_sentiment_score

    def train_and_evaluate(self):
        df = self.data.copy()
        df['Target'] = df['Close'].shift(-1)
        df.dropna(inplace=True)
        
        features = ['Close', 'MA_10', 'MA_50', 'Volume', 'News_Proxy']
        X = df[features]
        y = df['Target']
        
        # LEAKAGE PREVENTION: Chronological Split (No Shuffling)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        
        # REQUIRED SUBMISSION FILE 2: prediction_log.csv 
        log_df = pd.DataFrame({
            'Date': df.iloc[split_idx:]['Date'],
            'Actual Closing Price': y_test,
            'Predicted Closing Price': predictions
        })
        log_df.to_csv("prediction_log.csv", index=False)
        print("[*] Generated Submission File: prediction_log.csv")
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        print(f"[*] Model RMSE: {rmse:.2f}")

    def predict_next_day(self, live_sentiment):
        latest_data = self.data.iloc[[-1]].copy()
        features = ['Close', 'MA_10', 'MA_50', 'Volume', 'News_Proxy']
        base_prediction = self.model.predict(latest_data[features])[0]
        
        # Hybrid Adjustment
        adjustment = base_prediction * 0.005 if live_sentiment > 0.2 else (-base_prediction * 0.005 if live_sentiment < -0.2 else 0)
        return base_prediction + adjustment

if __name__ == "__main__":
    # Settings
    STOCK = "TSLA"
    START = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    END = datetime.now().strftime("%Y-%m-%d")
    
    # Execution
    engine = KassandraEngine(STOCK, START, END)
    engine.fetch_market_data()
    sentiment = engine.fetch_live_sentiment()
    engine.feature_engineering(sentiment)
    engine.train_and_evaluate()
    price = engine.predict_next_day(sentiment)
    
    print(f"\nFINAL PREDICTION ({STOCK}): ${price:.2f}")