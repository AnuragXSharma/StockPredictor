# StockPredictor
Predict Price of Share based on historical data
# Objective
Build a machine learning model that forecasts Apple's (AAPL) future stock closing price using historical stock market data. The goal is to identify patterns in past prices and evaluate how accurately the model can predict future closing prices.
# Data Needed
I will use historical Apple stock market data, including:
Daily closing prices: To use as the primary variable for predicting future stock prices.
Daily opening, highest, and lowest prices: To understand daily price movements.
Trading volume: To examine whether trading activity is related to price changes.
Historical dates: To identify trends and patterns over time.
I plan to use approximately five years of historical data, which should provide a reasonable starting point for building and testing the model.

# Techniques I Might Use
Time Series Analysis (ARIMA): To forecast future closing prices based on historical price patterns.
Linear Regression: To establish a simple baseline model using historical prices to predict future closing prices.
Model Evaluation: To compare predicted prices with actual prices using Mean Absolute Error (MAE) and determine how well the model performs on unseen data.
Methodology

# Forecasting Apple (AAPL) Closing Prices

**Capstone, Initial Report and Exploratory Data Analysis (Assignment 20.1)**

📓 **Notebook:** [AAPL_EDA_and_Baseline.ipynb]

## Research question
Can historical daily market data (open, high, low and close prices, and trading volume) forecast Apple's **next-day closing price** more accurately than a simple "no change" forecast?

## Data
- **Source:** Yahoo Finance, downloaded with the `yfinance` Python library
- **Period:** 5 years of trading days, Dec 27, 2021 → Dec 23, 2026 (1,255 rows)
- **Columns:** Date, Open, High, Low, Close, Volume
- The notebook downloads the data on its first run and saves it to `data/AAPL_daily.csv`, so the analysis can be reproduced.

## Methodology
1. **Data cleaning:** checked for missing values (prices forward-filled, volume median-filled), removed duplicate rows and dates, and checked that High ≥ Open/Close ≥ Low with positive prices and volume.
2. **Outlier analysis:** applied the IQR and |z| > 3 rules to daily returns and volume. The extreme days are real market events, so they were kept.
3. **Feature engineering:** daily and log returns, 20/50/200-day moving averages, 20-day volatility, intraday range, overnight gap, RSI(14), volume z-score, calendar variables (weekday, month, year), up/down direction, lagged closes, and the target (next-day close).
4. **EDA:** price trend and volume, return distribution and volatility, weekday/month/direction views, yearly performance, feature correlations, and autocorrelation.
5. **Baseline modeling:** time-ordered 80/20 train/test split; a naive persistence model (tomorrow = today) and a Linear Regression on lagged closes, moving averages, volatility, range and volume.

## Evaluation metric
**Mean Absolute Error (MAE)** in US dollars is the average size of the forecast error.
- **Interpretable:** "MAE = $X" means the forecast is off by $X per day on average.
- **Robust:** less sensitive than RMSE to the outlier days found in the EDA.
- **Fits the goal:** the project asks how close the forecast price is to the actual price.

Supporting metrics: RMSE, MAPE and direction accuracy.

## Summary of findings

### Baseline model results (test period: Jan 9 – Dec 23, 2026, average price $303.90)

| Model | MAE ($) | RMSE ($) | MAPE (%) | Direction accuracy |
|---|---|---|---|---|
| Naive (tomorrow = today) | **3.61** | 4.91 | 1.19 | n/a |
| Linear Regression | **3.61** | 4.94 | 1.20 | 51.9% |

**Benchmark for the final models: MAE = $3.61** (about 1.2% of the price).

### Key findings from the EDA

| Area | Finding |
|---|---|
| **Data quality** | No missing values, no duplicate rows or dates. All consistency checks passed (High ≥ Open/Close ≥ Low, positive prices and volume, no unexpected gaps). |
| **Price trend** | Fell through 2022 to a low of about $125 in early 2023, then trended up to a high of about $358 in late 2026 (about $342 at the end of the data). |
| **Daily returns** | Average +0.07% per day, standard deviation 1.76%. Strong fat tails (excess kurtosis 6.8): extreme days are much more common than a normal distribution predicts. |
| **Outliers** | 66 days (5.3%) outside the IQR whiskers and 14 beyond 3 standard deviations. Largest: **+15.3% on Apr 9, 2025** (tariff-pause rally) and **−9.3% on Apr 3, 2025** (tariff sell-off). They are real events, so they were kept. |
| **By year** | 2022 had the most volatile typical days (IQR ≈ 3.0%). 2025 had the calmest typical days (IQR ≈ 1.3%) but the most extreme days (31 outliers). |
| **Volume** | Related to the *size* of moves (correlation 0.44 with the absolute return) but not their *direction* (−0.01). |
| **Calendar effects** | None reliable. The median return is close to 0% on every weekday, and 52.4% of all days were up days. |
| **Autocorrelation** | Prices are strongly autocorrelated, but daily returns are not: tomorrow's price is close to today's, but the change is hard to predict. |
| **Baseline model** | Linear Regression puts a weight of +1.04 on today's close and ≤ 0.13 on every other feature, so it effectively copies the naive forecast. |
- **Data quality:** no missing values, no duplicate rows or dates, and every consistency check passed (High ≥ Open/Close ≥ Low, positive prices and volume, no unexpected gaps).
- **Price trend:** AAPL fell through 2022 to a low of about $125 in early 2023, then trended up to about $358 at its high in late 2026 (about $342 at the end of the data).
- **Returns:** the average daily return is +0.07% with a standard deviation of 1.76%. The distribution has strong fat tails (excess kurtosis 6.8): extreme days are much more common than a normal distribution predicts. Volatility comes in clusters, and the biggest burst was April 2025.
- **Outliers:** 66 days (5.3%) fall outside the IQR whiskers and 14 days are more than 3 standard deviations from the mean. The largest were **+15.3% on Apr 9, 2025** (the tariff-pause rally) and **−9.3% on Apr 3, 2025** (the tariff sell-off). They are real events, so they were kept.
- **By year:** 2022 was the most volatile year for typical days (IQR of daily returns ≈ 3.0%). 2025 had the calmest typical days (IQR ≈ 1.3%) but the most extreme days (31 outliers), driven by the April 2025 tariff swings.
- **Volume** is related to the *size* of daily moves (correlation 0.44 with the absolute return) but not their *direction* (−0.01).
- **No reliable calendar effect:** the median return is close to 0% on every weekday, and up days make up 52.4% of all days overall. Monthly averages vary, but 5 years is too few to trust them.
- **Autocorrelation:** prices are strongly autocorrelated, but daily returns are not. Tomorrow's price is close to today's, but the change is hard to predict.
- **Baseline (test period Jan 9 – Dec 23, 2026, average price $303.90):** Linear Regression's MAE ($3.61) is **the same as the naive forecast's** ($3.61, about 1.2% of the price). Its weight on today's close is +1.04, while every other feature has a weight of 0.13 or less. Its up/down calls are right 51.9% of the time, close to a coin flip. **The naive MAE of $3.61 is the benchmark the final models must beat.**


## Next steps
- Model **daily returns** instead of price levels, then convert back to price.
- Add **ARIMA, Ridge, Random Forest and Gradient Boosting**, with technical indicators and market context (S&P 500, VIX).
- Use **walk-forward validation** (monthly retraining) and a **Diebold–Mariano test** to check whether any gain over the naive baseline is statistically significant.
- Compare forecast horizons of 1, 5 and 20 trading days.

## Repository structure
```
AAPL-Price-Forecast/
├── README.md                     ← this summary
├── AAPL_EDA_and_Baseline.ipynb   ← cleaning, EDA and baseline models
├── requirements.txt              ← Python packages
├── data/
│   └── AAPL_daily.csv            ← raw daily data (downloaded and saved by the notebook)
└── images/                       ← figures used in this README
```

*Educational project, not investment advice.*
