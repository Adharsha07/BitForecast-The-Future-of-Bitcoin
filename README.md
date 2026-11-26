# BitForecast: The Future of Bitcoin

Time-series analysis of daily Bitcoin prices from September 2014 to March 2024 (3,464 days). The project looks at price trend and risk separately: ARIMA models for the price level, and GARCH models for volatility.

## What the notebook does

1. **Explore the data.** Load daily open, high, low, close and volume, then fill gaps forward.
2. **Trend and risk.** Compute daily returns, a 30-day moving average of the closing price and 30-day rolling volatility, and plot them.
3. **Forecast the price with ARIMA.** Train on the first 80% of days (2,771) and test on the last 20% (693). Grid-search the (p, d, q) orders and compare them by error.
4. **Model volatility with GARCH.** Fit GARCH(1,1), GARCH(1,2) and GARCH(2,1) to daily returns, compare them, and forecast volatility 10 days ahead.

## Results

| Model | RMSE (USD) | MAE (USD) | MAPE | R² |
| --- | --- | --- | --- | --- |
| ARIMA(1,1,1) | 15,661 | 14,096 | 60.6% | −1.52 |

- **Price is hard to forecast far ahead.** Over a 693-day test window, ARIMA forecasts drift toward a flat line while the real price moves sharply. The negative R² means the forecast does worse than predicting the average. This is the expected behaviour of a linear model on a non-stationary, regime-changing series, and it is the main lesson of the price half of the project.
- **Volatility is more predictable than price.** GARCH captures volatility clustering: calm and turbulent periods each tend to persist. GARCH(2,1) gave the best fit of the three variants.

## Files

| File | Contents |
| --- | --- |
| `bitforecast.ipynb` | The full analysis |
| `BTC_1.csv` | Daily BTC-USD prices, 2014-09-17 to 2024-03-11 (the notebook's dataset) |
| `BTC.csv`, `BTC-USD.csv` | Shorter extracts of the same series |
| `bitforecast-slides.pptx` | Presentation slides |
| `Proj_pro_1.pdf` | Project write-up |

## Run it

```bash
pip install pandas numpy matplotlib statsmodels scikit-learn arch jupyter
jupyter notebook bitforecast.ipynb
```

## Tools

Python, pandas, NumPy, Matplotlib, statsmodels (ARIMA), arch (GARCH), scikit-learn (metrics).

This is a learning project, not investment advice.
