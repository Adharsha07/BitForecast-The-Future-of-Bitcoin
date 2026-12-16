"""Score simple baselines on the notebook's 80/20 split, for comparison with ARIMA.

Run: python3 baselines.py   (needs pandas and numpy)
"""
import numpy as np
import pandas as pd

df = pd.read_csv("BTC_1.csv", parse_dates=["Date"]).set_index("Date").ffill()
price = df["Adj Close"]
split = int(len(price) * 0.8)
train, test = price[:split], price[split:]


def score(name, pred):
    err = test.to_numpy() - np.asarray(pred, dtype=float)
    rmse = np.sqrt(np.mean(err**2))
    mae = np.mean(np.abs(err))
    mape = np.mean(np.abs(err / test.to_numpy())) * 100
    r2 = 1 - np.sum(err**2) / np.sum((test - test.mean()) ** 2)
    print(f"{name:40s} RMSE {rmse:>9,.0f}  MAE {mae:>9,.0f}  MAPE {mape:5.1f}%  R2 {r2:5.2f}")


print(f"train {len(train)} days to {train.index[-1].date()}, test {len(test)} days")
# Forecast all 693 test days at once, as the notebook's ARIMA does.
score("Naive: repeat last training price", np.full(len(test), train.iloc[-1]))
score("Mean of the training period", np.full(len(test), train.mean()))
# For context only: a one-day-ahead forecast uses each day's real previous price.
score("One day ahead: yesterday's price", price.shift(1)[split:])
