import yfinance as yf
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class KassandraEngine:
    def __init__(self, stock_symbol, start_date, end_date):
        self.stock_symbol = stock_symbol
        self.start_date = start_date
        self.end_date = end_date
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.data = None
        
    def fetch_market_data(self):
        """Fetches historical data using yfinance (Free API)."""
        print(f"[*] Fetching market data for {self.stock_symbol}...")
        try:
            ticker = yf.Ticker(self.stock_symbol)
            # Fetch extra data to allow moving averages to calculate for the start date
            start_dt = datetime.strptime(self.start_date, "%Y-%m-%d") - timedelta(days=100)
            df = ticker.history(start=start_dt.strftime("%Y-%m-%d"), end=self.end_date)
            
            if df.empty:
                raise ValueError("No data fetched. Check internet connection.")
                
            df = df[['Close', 'Volume']]
            df.reset_index(inplace=True)
            # Ensure timezone naivety
            df['Date'] = df['Date'].dt.tz_localize(None)
            self.data = df
            print(f"[*] Successfully fetched {len(df)} rows.")
        except Exception as e:
            print(f"[!] Error fetching market data: {e}")
            raise

    def fetch_live_sentiment(self):
        """Scrapes Google News RSS for REAL-TIME sentiment."""
        print(f"[*] Scraping live sentiment for {self.stock_symbol}...")
        url = f"https://news.google.com/rss/search?q={self.stock_symbol}+stock&hl=en-US&gl=US&ceid=US:en"
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, features="xml")
            items = soup.findAll('item')
            
            if not items:
                return 0.0
                
            # Analyze top 20 headlines
            sentiments = []
            for item in items[:20]:
                text = item.title.text
                blob = TextBlob(text)
                sentiments.append(blob.sentiment.polarity)
            
            avg_score = np.mean(sentiments)
            print(f"[*] Live Sentiment Score: {avg_score:.4f}")
            return avg_score
        except Exception as e:
            print(f"[!] Warning: Sentiment scraping failed ({e}). Defaulting to 0.")
            return 0.0

    def feature_engineering(self, live_sentiment_score):
        """Generates technical indicators and imputes historical sentiment."""
        df = self.data.copy()
        
        # 1. Technical Indicators (Math)
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        df['Daily_Return'] = df['Close'].pct_change()
        # "News Proxy": Volume spikes often indicate news events
        df['News_Proxy'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
        
        # 2. Historical Sentiment Simulation (The "Proxy Logic")
        # Since we can't scrape news from 2023 for free, we simulate it for training
        # based on the logic that Big Price Moves = Strong News.
        # We scale Daily_Return to look like a sentiment score (-1 to 1).
        df['Live_Sentiment'] = df['Daily_Return'].apply(
            lambda x: 0 if pd.isna(x) else min(max(x * 10, -0.95), 0.95)
        )
        
        # 3. Inject the REAL Live Sentiment for the latest data point
        # This is the value used for tomorrow's prediction
        if live_sentiment_score != 0:
            df.iloc[-1, df.columns.get_loc('Live_Sentiment')] = live_sentiment_score
        
        # Remove NaN rows created by rolling windows
        df.dropna(inplace=True)
        self.data = df
        
        # --- SUBMISSION REQUIREMENT 1: Feature CSV ---
        # Saves the processed data to 'features.csv'
        df.to_csv("features.csv", index=False)
        print("[*] Generated Submission File: features.csv")

    def train_and_evaluate(self):
        """Trains model and generates prediction log."""
        df = self.data.copy()
        
        # Target: Predict Next Day's Close
        df['Target'] = df['Close'].shift(-1)
        df.dropna(inplace=True)
        
        features = ['Close', 'MA_10', 'MA_50', 'Volume', 'News_Proxy', 'Live_Sentiment']
        X = df[features]
        y = df['Target']
        
        # LEAKAGE PREVENTION: Chronological Split (80% Train, 20% Test)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        
        # Evaluation
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        print(f"[*] Model Trained. Test RMSE: {rmse:.2f}")
        
        # --- SUBMISSION REQUIREMENT 2: Prediction Log CSV ---
        # Saves the predictions to 'prediction_log.csv'
        log_df = pd.DataFrame({
            'Date': df.iloc[split_idx:]['Date'],
            'Actual Closing Price': y_test,
            'Predicted Closing Price': predictions
        })
        log_df.to_csv("prediction_log.csv", index=False)
        print("[*] Generated Submission File: prediction_log.csv")

    def predict_tomorrow(self, live_sentiment):
        """Predicts the closing price for the next trading day."""
        # Get the very last row of data (today)
        latest_data = self.data.iloc[[-1]].copy()
        
        features = ['Close', 'MA_10', 'MA_50', 'Volume', 'News_Proxy', 'Live_Sentiment']
        
        # 1. Base ML Prediction
        base_pred = self.model.predict(latest_data[features])[0]
        
        # 2. Hybrid Sentiment Adjustment
        # If news is very positive/negative, nudge the prediction slightly
        adjustment = 0
        if live_sentiment > 0.15:
            adjustment = base_pred * 0.005 # +0.5% boost
        elif live_sentiment < -0.15:
            adjustment = -base_pred * 0.005 # -0.5% drop
            
        final_pred = base_pred + adjustment
        return final_pred

# --- MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    print("--- PROJECT KASSANDRA PIPELINE STARTED ---")
    
    # Configuration
    STOCK = "TSLA"
    # End date is today
    END_DATE = datetime.now().strftime("%Y-%m-%d")
    # Start date is 1 year ago
    START_DATE = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    # Initialize Engine
    engine = KassandraEngine(STOCK, START_DATE, END_DATE)
    
    # 1. Fetch Data
    engine.fetch_market_data()
    
    # 2. Get Real-Time Sentiment
    sentiment_score = engine.fetch_live_sentiment()
    
    # 3. Process Features & Save CSVs
    engine.feature_engineering(sentiment_score)
    
    # 4. Train Model
    engine.train_and_evaluate()
    
    # 5. Final Prediction
    price = engine.predict_tomorrow(sentiment_score)
    
    print("\n" + "="*50)
    print(f"FINAL PREDICTION FOR {STOCK}")
    print(f"Live News Sentiment: {sentiment_score:.4f}")
    print(f"PREDICTED CLOSING PRICE (Next Trading Day): ${price:.2f}")
    print("="*50)
    print("\n[!] SUCCESS: Pipeline complete. 'features.csv' and 'prediction_log.csv' are ready.")
