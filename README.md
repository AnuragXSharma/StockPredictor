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
# Data cleaning:
checked for missing values (prices forward-filled, volume median-filled), removed duplicate rows and dates, and checked that High ≥ Open/Close ≥ Low with positive prices and volume.
Outlier analysis: applied the IQR and |z| > 3 rules to daily returns and volume. The extreme days are real market events, so they were kept.
Feature engineering: daily and log returns, 20/50/200-day moving averages, 20-day volatility, intraday range, overnight gap, RSI(14), volume z-score, calendar variables (weekday, month, year), up/down direction, lagged closes, and the target (next-day close).
EDA: price trend and volume, return distribution and volatility, weekday/month/direction views, yearly performance, feature correlations, and autocorrelation.
Baseline modeling: time-ordered 80/20 train/test split; a naive persistence model (tomorrow = today) and a Linear Regression on lagged closes, moving averages, volatility, range and volume.
# Evaluation metric
Mean Absolute Error (MAE) in US dollars is the average size of the forecast error.
Interpretable: "MAE = $X" means the forecast is off by $X per day on average.
Robust: less sensitive than RMSE to the outlier days found in the EDA.
Fits the goal: the project asks how close the forecast price is to the actual price.
Supporting metrics: RMSE, MAPE and direction accuracy.
# Summary of findings
Model (test period)	MAE ($)	MAPE (%)	Direction accuracy
Naive (tomorrow = today)	NAIVE_MAE	NAIVE_MAPE	n/a
Linear Regression	LR_MAE	LR_MAPE	LR_DIR
Data quality: MISSING_SUMMARY. DUPLICATE_SUMMARY. All price/volume consistency checks passed.
Returns: daily returns average about MEAN_RET% with a standard deviation of STD_RET%, and fat tails (excess kurtosis KURT). Volatility comes in clusters.
Volume is related to the size of daily moves (correlation VOL_ABS) but not their direction (VOL_DIR).
No reliable calendar effect: returns and the up/down split are similar across weekdays. Monthly averages vary, but there are too few years to trust them.
Autocorrelation: prices are strongly autocorrelated, but daily returns are not. Tomorrow's price is close to today's, but the change is hard to predict.
Baseline: Linear Regression's MAE is LR_VS_NAIVE the naive forecast. It relies almost entirely on today's close. The naive MAE of $NAIVE_MAE is the benchmark the final models must beat.
![Price and volume](images/price_volume.png)
![Baseline predictions](images/baseline_predictions.png)
# Next steps
Model daily returns instead of price levels, then convert back to price.
Add ARIMA, Ridge, Random Forest and Gradient Boosting, with technical indicators and market context (S&P 500, VIX).
Use walk-forward validation (monthly retraining) and a Diebold–Mariano test to check whether any gain over the naive baseline is statistically significant.
Compare forecast horizons of 1, 5 and 20 trading days.
