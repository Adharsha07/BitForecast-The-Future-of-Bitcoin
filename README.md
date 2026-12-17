# BitForecast: The Future of Bitcoin

Time-series analysis of daily Bitcoin prices from September 2014 to March 2024 (3,464 days). The project looks at price trend and risk separately: ARIMA models for the price level, and GARCH models for volatility.

## What the notebook does

1. **Explore the data.** Load daily open, high, low, close and volume, then fill gaps forward.
2. **Trend and risk.** Compute daily returns, a 30-day moving average of the closing price and 30-day rolling volatility, and plot them.
3. **Forecast the price with ARIMA.** Train on the first 80% of days (2,771) and test on the last 20% (693). Grid-search the (p, d, q) orders and compare them by error.
4. **Model volatility with GARCH.** Fit GARCH(1,1), GARCH(1,2) and GARCH(2,1) to daily returns, compare them, and forecast volatility 10 days ahead.

## Architecture and flow

### Architecture diagram

This shows the parts of the project and how the price data moves through them. Everything except the baselines runs inside `bitforecast.ipynb`.

```mermaid
flowchart TB
    subgraph IN["Input"]
        CSV[("BTC_1.csv<br/>3,464 daily rows, 2014 to 2024")]
    end
    subgraph PREP["Preparation in bitforecast.ipynb"]
        LOAD["Load and describe<br/>pd.read_csv"]
        CLEAN["Date index and forward fill"]
        FEAT["Daily Return, 30-day MA,<br/>30-day Volatility"]
        SPLIT["80/20 split by time<br/>train 2,771 and test 693 days"]
        RET["Returns as pct_change x 100<br/>non-finite rows dropped"]
    end
    subgraph PRICE["Price models with statsmodels"]
        A111["ARIMA(1,1,1)<br/>693-day forecast"]
        GRID["Grid search over 48 orders<br/>picked by test MSE"]
        A203["ARIMA(2,0,3)<br/>train fit, then full-data refit"]
    end
    subgraph BASE["Baselines in baselines.py"]
        NAIVE["Naive and training-mean<br/>forecasts on the same split"]
    end
    subgraph RISK["Volatility models with arch"]
        GARCH["arch_model, zero mean<br/>GARCH(1,1), (1,2), (2,1)"]
    end
    subgraph EVAL["Scoring"]
        MET["RMSE, MAE, MAPE, R2<br/>scikit-learn and numpy"]
        IC["Log-likelihood, AIC, BIC<br/>from model summaries"]
    end
    subgraph OUT["Outputs"]
        CHARTS["Notebook charts<br/>price, returns, ACF and PACF"]
        VFC["10-day volatility forecast<br/>GARCH(1,1) and GARCH(1,2)"]
        TABLES["Results tables<br/>in this README"]
        DECK["bitforecast-slides.pptx<br/>Proj_pro_1.pdf"]
    end
    CSV --> LOAD --> CLEAN
    CLEAN --> FEAT --> CHARTS
    CLEAN --> SPLIT
    CLEAN --> RET
    SPLIT --> A111 --> MET
    SPLIT --> GRID --> A203 --> CHARTS
    CSV --> NAIVE --> MET
    RET --> GARCH
    GARCH --> IC
    GARCH --> VFC
    MET --> TABLES
    IC --> TABLES
    CHARTS -.-> DECK
```

The notebook reads one CSV, indexes it by date and fills the one blank day forward. From there it splits three ways: trend and risk columns that are only plotted, a time-ordered 80/20 split for the ARIMA price models, and percentage returns for the GARCH volatility models. `baselines.py` reads the same CSV on its own and scores the naive and mean forecasts on the same split, so they can sit next to ARIMA in the results table. The slides and the PDF write-up are separate documents; no code produces them, so their link is dotted.

### Step-by-step flow

This is the order the notebook runs in, from loading the file to the volatility forecast.

```mermaid
flowchart TD
    S(["Start: run bitforecast.ipynb"])
    L["Load BTC_1.csv and print summary stats"]
    C["Set Date as index and forward fill gaps"]
    F["Add return, moving average and volatility columns, plot them"]
    SP["Split by time: first 80% train, last 20% test"]
    A["Fit ARIMA(1,1,1), forecast all 693 test days"]
    M["Score RMSE, MAE, MAPE and R2 on the test days"]
    G["Try the next order: p 0 to 3, d 0 to 2, q 0 to 3"]
    D1{"Does the order fit?"}
    D2{"Test MSE lower than the best so far?"}
    K["Keep it as the best order"]
    D3{"All 48 orders tried?"}
    B["Fit best order ARIMA(2,0,3) on train, refit on all days, forecast 30 days"]
    R["Turn prices into daily percentage returns"]
    GA["Fit GARCH(1,1), GARCH(1,2) and GARCH(2,1)"]
    V["Forecast volatility 10 days ahead"]
    E(["End: charts, metrics and model summaries"])
    S --> L --> C --> F --> SP --> A --> M --> G --> D1
    D1 -- "no, error" --> D3
    D1 -- "yes" --> D2
    D2 -- "yes" --> K --> D3
    D2 -- "no" --> D3
    D3 -- "no" --> G
    D3 -- "yes" --> B --> R --> GA --> V --> E
```

The main decision is inside the grid search: an order that fails to fit is skipped, and an order that fits replaces the current best only if its error on the test days is lower. Because the test days pick the winner, the grid's best score is optimistic, as the Results section explains. The GARCH step has no automatic choice; the three models are compared afterwards by their AIC and BIC.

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
