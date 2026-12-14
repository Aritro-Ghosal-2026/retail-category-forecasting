# Category Sales Forecasting for Two Retail Formats

Forecasts the next **4 months (17 weeks)** of sales for every product category in two retail store formats, using **24 months** of weekly history. Statistical models and a global LightGBM are compared in a rolling-origin backtest.

**Headline result:** the selected model is an average of LightGBM and Theta. Its forecasts are off by **8.5%** of sales over a 17-week horizon (WAPE), against **12.1%** for the seasonal-naive baseline. That is a **30% reduction in error**, measured on three backtest folds the models never trained on.

![Model comparison](images/model_comparison.png)

---

## The problem

An FMCG analytics team receives 24 months of weekly sales from two retail chains, for example a big-box chain like DMart and a smaller-format chain. For each chain it must forecast the next 4 months of sales for every product category.

Real data from Indian chains is not public, so this project uses the **[Corporación Favorita](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)** dataset: real daily sales from an Ecuadorian supermarket chain, with promotions and holidays.

| Brief | This project |
| --- | --- |
| Two retailers | Two Favorita store formats: **Format A** (8 large stores) and **Format D** (14 stores) |
| ~60 categories | **31 product families** per format → **62 weekly series** |
| 24 months of history | **104 weeks** of training data per forecast |
| Next 4 months | **17-week** horizon |

## Approach

```
daily sales, 54 stores
      |
1. like-for-like panel   keep only stores trading every week (no openings or closures)
      |
2. weekly series         format x family; recording gaps before June 2015 removed
      |
3. features              promotions, national holidays, paydays, week of year
                         (all known in advance; oil price excluded because it is not)
      |
4. models                naive, seasonal naive, ETS, Theta, MSTL, global LightGBM, ensemble
      |
5. backtest              3 origins x 17 weeks, each trained on the previous 104 weeks
      |
6. analysis              intervals, ABC-XYZ error, holiday weeks, 24 months vs full history
      |
7. final forecast        next 17 weeks per format x family, with 80% intervals
```

### Key decisions
- **Like-for-like stores.** A store opening mid-history inflates the format total without any change in demand. Five stores that opened or closed during the period are excluded.
- **Recording gaps.** Seven families show zero sales in the same weeks up to May 2015. These are data gaps, not real demand, so their earlier weeks are dropped. BOOKS and BABY CARE are dropped completely: one has almost no history and the other almost no sales.
- **Only features known at forecast time.** Promotions are treated as a planned calendar. Oil prices are left out because nobody knows them 4 months ahead.
- **Rolling-origin backtest.** Three forecast origins (Dec 2016, Feb 2017, Apr 2017) instead of one lucky split. The first origin falls on the Christmas peak, which is a hard test.
- **WAPE as the main metric**, because it weights errors by sales the way planners do. MASE, which weights every series equally, is reported alongside it.

## Results

| Model | Fold 1 | Fold 2 | Fold 3 | **WAPE** | MASE | Bias |
| --- | --- | --- | --- | --- | --- | --- |
| **Ensemble (LightGBM + Theta)** | 10.8% | 7.2% | 7.3% | **8.5%** | 1.13 | +1.2% |
| LightGBM (global) | 10.7% | 8.3% | 8.1% | 9.0% | 1.24 | −1.0% |
| Theta | 14.3% | 8.1% | 7.9% | 10.1% | 1.20 | +3.5% |
| Seasonal naive | 12.4% | 12.1% | 11.8% | 12.1% | 1.25 | −7.3% |
| MSTL | 13.1% | 13.2% | 10.2% | 12.2% | 1.09 | −6.3% |
| ETS | 22.5% | 7.5% | 7.2% | 12.5% | 1.97 | +4.1% |
| Naive | 27.8% | 9.2% | 9.1% | 15.5% | 2.18 | +1.1% |

**What the backtest shows**
- **LightGBM is the most robust single model.** It is the best model in fold 1, where training ends on the Christmas peak. Its lags, holiday and week-of-year features tell it the peak is seasonal.
- **ETS and Naive collapse after a peak** (22–28% error in fold 1), because they carry the December level into January. On flat periods they are competitive.
- **Theta complements LightGBM.** Their errors differ, so the average beats both.
- **WAPE and MASE disagree.** MSTL has the best MASE: LightGBM is weaker on small, noisy families, which MASE weights equally with large ones.
- **ETS never picks a seasonal form.** With two years of weekly data, a 52-week seasonal pattern is too many parameters for two cycles.

### What the features add (LightGBM ablation)

| Removed feature | WAPE | Change |
| --- | --- | --- |
| None (full model) | 9.0% | — |
| Promotions | 10.5% | **+1.4 pts**, and biased low (−3.8%) |
| 52-week lag | 9.7% | +0.6 pts |
| Payday flags | 8.8% | −0.2 pts (no help) |

Promotions are the most valuable feature, even though their raw correlation with sales is weak. The payday flags were a reasonable idea from the data exploration but did not help. They are reported as a negative result.

### Where the forecast is accurate, and where it isn't

![Error for the largest series](images/error_by_series.png)

| Segment | Series | Share of sales | WAPE |
| --- | --- | --- | --- |
| A, stable/moderate (AX + AY) | 10 | 80% | ~8% |
| B, stable (BX) | 8 | 11% | 7.1% |
| C, volatile (CZ) | 13 | 1.3% | 26.5% |

- Holiday weeks are harder: **11.7%** error against **7.3%** in other weeks.
- **80% prediction intervals**, calibrated on backtest errors and tested leave-one-fold-out, cover 81–85% of actuals in folds 2–3 but only 61% after the Christmas origin. Intervals for forecasts made right after a seasonal peak should be widened.

### Is 24 months of history enough?

On the 40 series with clean data since 2013, refitting on **all history** instead of 24 months:

| Model | 24 months | Full history | Change |
| --- | --- | --- | --- |
| Theta | 10.0% | 8.4% | **−17%** |
| Ensemble | 8.3% | 8.1% | −2% |
| LightGBM | 8.5% | 9.1% | +7% |

Per-series models like Theta are short of data with only two yearly cycles. The global LightGBM learns seasonality from all 62 series at once and doesn't need the extra years. **Recommendation:** ask the retailer for longer history where it exists.

## Final forecast

![Final forecast](images/final_forecast.png)

The notebook writes `outputs/forecast_next_17_weeks.csv` (1,054 rows: format, family, week, forecast, 80% interval). Future promotions are assumed to match the same week last year, scaled by recent promotion growth. In production, the retailer's promotion calendar would be used instead.

## Limitations and next steps
- Add **hierarchical reconciliation** (MinT), so family forecasts add up exactly to format totals.
- Use a real **promotion calendar**, which would also allow promotion what-if scenarios.
- Run **more backtest origins across a full year**, to measure December accuracy directly.
- Tune hyperparameters with **nested time-series cross-validation** (they are fixed defaults here).
- Try a better **month-start calendar feature** in place of the payday flags.

## How to run

```bash
git clone https://github.com/Aritro-Ghosal-2026/retail-category-forecasting.git
cd retail-category-forecasting
pip install -r requirements.txt
```

The data is not included because Kaggle competition data can't be redistributed. Download it yourself:
1. Go to the [Kaggle competition page](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), sign in and accept the rules.
2. From the **Data** tab, put `train.csv`, `stores.csv` and `holidays_events.csv` in a `data/` folder.
3. Run `jupyter notebook retail_category_forecasting.ipynb`. A full run takes about a minute.

```
retail-category-forecasting/
├── retail_category_forecasting.ipynb   full analysis, with outputs
├── images/                             charts used in this README
├── requirements.txt
└── README.md
```

**Tools:** Python, pandas, statsforecast, mlforecast, LightGBM, scikit-learn, matplotlib, seaborn
