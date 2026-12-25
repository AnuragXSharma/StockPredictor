# Forecasting Apple (AAPL) Closing Prices

**Capstone, Initial Report and Exploratory Data Analysis (Assignment 20.1)**

📓 **Notebook:** [AAPL_EDA_and_Baseline.ipynb](AAPL_EDA_and_Baseline.ipynb)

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
| Model (test period) | MAE ($) | MAPE (%) | Direction accuracy |
|---|---|---|---|
| Naive (tomorrow = today) | **3.61** | 1.19 | n/a |
| Linear Regression | **3.61** | 1.20 | 51.9% |

- **Data quality:** no missing values, no duplicate rows or dates, and every consistency check passed (High ≥ Open/Close ≥ Low, positive prices and volume, no unexpected gaps).
- **Price trend:** AAPL fell through 2022 to a low of about $125 in early 2023, then trended up to about $358 at its high in late 2026 (about $342 at the end of the data).
- **Returns:** the average daily return is +0.07% with a standard deviation of 1.76%. The distribution has strong fat tails (excess kurtosis 6.8): extreme days are much more common than a normal distribution predicts. Volatility comes in clusters, and the biggest burst was April 2025.
- **Outliers:** 66 days (5.3%) fall outside the IQR whiskers and 14 days are more than 3 standard deviations from the mean. The largest were **+15.3% on Apr 9, 2025** (the tariff-pause rally) and **−9.3% on Apr 3, 2025** (the tariff sell-off). They are real events, so they were kept.
- **By year:** 2022 was the most volatile year for typical days (IQR of daily returns ≈ 3.0%). 2025 had the calmest typical days (IQR ≈ 1.3%) but the most extreme days (31 outliers), driven by the April 2025 tariff swings.
- **Volume** is related to the *size* of daily moves (correlation 0.44 with the absolute return) but not their *direction* (−0.01).
- **No reliable calendar effect:** the median return is close to 0% on every weekday, and up days make up 52.4% of all days overall. Monthly averages vary, but 5 years is too few to trust them.
- **Autocorrelation:** prices are strongly autocorrelated, but daily returns are not. Tomorrow's price is close to today's, but the change is hard to predict.
- **Baseline (test period Jan 9 – Dec 23, 2026, average price $303.90):** Linear Regression's MAE ($3.61) is **the same as the naive forecast's** ($3.61, about 1.2% of the price). Its weight on today's close is +1.04, while every other feature has a weight of 0.13 or less. Its up/down calls are right 51.9% of the time, close to a coin flip. **The naive MAE of $3.61 is the benchmark the final models must beat.**

![Price and volume](images/price_volume.png)
![Outlier days over time](images/outliers_timeline.png)
![Daily returns by year](images/returns_by_year.png)
![Baseline predictions](images/baseline_predictions.png)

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

## How to run
```bash
pip install -r requirements.txt
jupyter notebook AAPL_EDA_and_Baseline.ipynb
```

*Educational project, not investment advice.*
