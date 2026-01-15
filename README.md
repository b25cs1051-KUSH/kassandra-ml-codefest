# kassandra-ml-codefest
It is a repo for participating in the ml codefest competition
# Project Kassandra: Universal Sentiment Engine
Name :KUSH PATHAK
 FinTech (Prometeo '26)

## 1. Project Overview
Project Kassandra is a robust machine learning pipeline designed to predict the next-day closing price of a stock (e.g., TSLA). Unlike traditional models that rely solely on historical price data, our engine integrates **Alternative Data** by "listening" to the real world.

It combines **Quantitative Analysis** (Market Inertia, Volume Shocks) with **Qualitative Analysis** (Live News Sentiment) to generate a holistic prediction.

## 2. Key Features
* **Alternative Data Engine:** Scrapes live Google News RSS feeds and quantifies public sentiment using Natural Language Processing (`TextBlob`).
* **Temporal Leakage Prevention:** Implements a strict chronological split (Training: First 80% / Testing: Last 20%) to ensure the model never "peeks" into the future.
* **Zero-Local-File Dependency:** The pipeline is fully compliant with the "No Local CSVs" rule. It fetches all raw data live from the internet via APIs (`yfinance`) and Scrapers (`requests`).
* **Sentiment Simulation:** To provide a rich training dataset, historical sentiment is imputed based on price-action volatility logic, while the final prediction uses *real-time* scraped data.

## 3. Repository Structure

├── kassandra_pipeline.py # The main executable pipeline script 
├── requirements.txt # List of dependencies
├── README.md # Project documentation
├── features.csv # [OUTPUT] The processed features used for training 
└── prediction_log.csv # [OUTPUT] Log of Actual vs Predicted prices (Test Set)

## 4. Quick Start Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt

Step 2: Run the Pipeline
Bash

python kassandra_pipeline.py

Step 3: View Results
Terminal: The script will print the Predicted Closing Price for the next trading day.

Files: Check features.csv to see the engineered data and prediction_log.csv to see the model's accuracy on the test set.
Submitted for ML Codefest Phase 2
