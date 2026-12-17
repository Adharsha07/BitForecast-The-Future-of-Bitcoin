# BitForecast: The Future of Bitcoin

Time-series analysis of daily Bitcoin prices from September 2014 to March 2024 (3,464 days). The project looks at price trend and risk separately: ARIMA models for the price level, and GARCH models for volatility.

## What the notebook does

1. **Explore the data.** Load daily open, high, low, close and volume, then fill gaps forward.
2. **Trend and risk.** Compute daily returns, a 30-day moving average of the closing price and 30-day rolling volatility, and plot them.
3. **Forecast the price with ARIMA.** Train on the first 80% of days (2,771) and test on the last 20% (693). Grid-search the (p, d, q) orders and compare them by error.
4. **Model volatility with GARCH.** Fit GARCH(1,1), GARCH(1,2) and GARCH(2,1) to daily returns, compare them, and forecast volatility 10 days ahead.

## Results

### Price: ARIMA does no better than a naive forecast

All rows forecast the 693 test days at once, starting from the last training day (18 April 2022). The naive and mean rows come from `baselines.py`; the ARIMA row comes from the notebook.

| Model | RMSE (USD) | MAE (USD) | MAPE | R² |
| --- | --- | --- | --- | --- |
| Naive: repeat the last training price | 15,682 | 14,115 | 60.7% | −1.53 |
| Mean of the training period | 19,377 | 16,677 | 54.0% | −2.86 |
| ARIMA(1,1,1) | 15,661 | 14,096 | 60.6% | −1.52 |

- **ARIMA(1,1,1) matches the naive forecast.** Its RMSE is 0.1% lower, which is no real difference. Over a long horizon its forecast flattens out near the last training price, which is exactly what the naive forecast does. In the notebook's grid search, ARIMA(0,1,0) is the naive forecast, and it scores the same (MSE 245.9M against 245.3M for ARIMA(1,1,1)).
- **The grid search's "best" order is not a fair test score.** ARIMA(2,0,3) has the lowest error in the grid (RMSE about 13,443), but the grid picks the order by its error on the test set, so that number is optimistic. A fair comparison would choose the order on a validation period inside the training data.
- **The later ARIMA(2,0,3) metrics cell is not a test score.** That cell refits the model on all the data, including the test days, then forecasts days after the data ends, so its RMSE of 30,057 compares forecasts with prices from different dates.
- **The large errors come from the horizon, not the method.** Forecasting one day ahead with yesterday's price gives a MAPE of 1.8%. Forecasting 693 days ahead from one starting point gives about 60% for every model here. A negative R² means the forecast does worse than predicting the test-period average.

### Volatility: GARCH(1,1) and GARCH(1,2) are close, and GARCH(2,1) adds nothing

| Model | Log-likelihood | AIC | BIC |
| --- | --- | --- | --- |
| GARCH(1,1) | −9,135.52 | 18,277.0 | **18,295.5** |
| GARCH(1,2) | −9,132.99 | **18,274.0** | 18,298.6 |
| GARCH(2,1) | −9,135.52 | 18,279.0 | 18,303.6 |

- **GARCH(2,1) is GARCH(1,1) with an unused term.** Its extra coefficient, alpha[2], is estimated at zero (p = 1.00), its log-likelihood is identical to GARCH(1,1), and it has the worst AIC and BIC of the three.
- **No clear winner between the other two.** AIC slightly prefers GARCH(1,2) and BIC slightly prefers GARCH(1,1), by about 3 points either way. The notebook forecasts volatility 10 days ahead twice, once with GARCH(1,1) and again in the final plot with GARCH(1,2).
- **Volatility clusters.** In GARCH(1,1), alpha + beta is about 0.96, so a burst of volatility fades slowly and calm and turbulent periods each tend to persist. The notebook fits GARCH to the full series and does not test volatility forecasts on held-out days, so this shows persistence, not forecast accuracy.

## Files

| File | Contents |
| --- | --- |
| `bitforecast.ipynb` | The full analysis |
| `baselines.py` | Naive and mean baselines on the same 80/20 split |
| `BTC_1.csv` | Daily BTC-USD prices, 2014-09-17 to 2024-03-11 (the notebook's dataset) |
| `BTC.csv`, `BTC-USD.csv` | Shorter extracts of the same series |
| `bitforecast-slides.pptx` | Presentation slides |
| `Proj_pro_1.pdf` | Project write-up |

## Run it

```bash
pip install pandas numpy matplotlib statsmodels scikit-learn arch jupyter
jupyter notebook bitforecast.ipynb
python3 baselines.py
```

## Tools

Python, pandas, NumPy, Matplotlib, statsmodels (ARIMA), arch (GARCH), scikit-learn (metrics).

This is a learning project, not investment advice.
