# EV Charging Demand Prediction and Usage Pattern Analysis

**72,796 charging sessions · 2,118 chargers · September 2021 to September 2022**

When do drivers plug in, how much demand will a session generate, and how reliably can an operator plan for tomorrow? This GUVI applied machine learning project uses historical charging records to answer each question at a different time scale.

[Run locally](#run-locally) · [Model comparisons](#model-comparisons) · [Dashboard gallery](#dashboard-gallery) · [Study report](Reports/Study.md) · [Presentation](Reports/Presentation.html)

![Streamlit usage dashboard showing the daily demand trend, busiest hours and location totals](Reports/images/usage.png)

## Operational findings

- **Evening arrivals peaked at 18:00.** Across the study period, 6,502 sessions started between 18:00 and 18:59. This is a useful window to investigate availability. The records do not measure queues.
- **Session counts and total demand tell different stories.** Public areas recorded 44 more sessions than apartments, yet apartments accounted for about 11,159 more demand units.
- **Charger history was the strongest signal.** Shuffling the charger's prior average demand raised regression RMSE by 1.85 and lowered classification ROC-AUC by 0.154 on a 512-session validation sample. This association does not establish causality.

## Run locally

Use an activated Anaconda environment. The project was tested on Windows with Python 3.14.6. The repository includes fitted pipelines and processed data, so the dashboard can run without retraining. Load joblib files only from a trusted copy.

```bash
git clone https://github.com/samnithu/EV-Charging-Demand-Prediction.git
cd EV-Charging-Demand-Prediction
python -m pip install -r requirements.txt
python -m streamlit run Dashboard/app.py
```

If you already have the project and dependencies, run only the last command from the project root. Open the local URL printed in the terminal. Press Ctrl+C to stop the server.

**Try it** — In *Usage*, choose apartment and check for 14,031 sessions. In *Session estimate*, vary the start time for one charger. Its history stays fixed at 30 September 2022. The historical scenarios cannot account for changes since then.

## Model comparisons

The charts rank candidates on **validation data**. The table below reports **test results** for the selected models. The dataset does not specify a physical unit for demand. Daily totals and session predictions have different scales.

| Task | Selected model | Test results |
|---|---|---|
| Demand at session start | XGBoost | MAE 9.84 · MSE 162.80 · RMSE 12.76 · R² 0.143 |
| High-demand alert | LightGBM | Accuracy 68.03% · Precision 65.63% · Recall 72.04% · F1 0.687 · ROC-AUC 0.750 |
| Next-day network total | Seven-day mean | MAE 489.84 · MSE 469,801.40 · RMSE 685.42 · R² 0.0012 |

### Session demand

![Validation RMSE of seven regressors including the training mean baseline](Reports/images/reg-validation.png)

XGBoost reduced validation RMSE by 13.1% versus predicting the training mean. Its lead over Random Forest was only 0.005 units. An earlier run also evaluated Random Forest on the test period and obtained a lower test RMSE of 12.36. We retained the validation winner. The [run history](PROJECT_PROGRESS.md) explains the settings change and why a fresh evaluation period is needed.

[Validation metrics](Reports/reg_validation.csv) · [Test metrics](Reports/reg_test.csv)

### High-demand alerts

![Validation ROC-AUC of seven classifiers with LightGBM narrowly leading Random Forest](Reports/images/clf-validation.png)

High demand means at least **14.215 units**, the training median. LightGBM led by ROC-AUC, which measures how well it ranks sessions. XGBoost had higher validation recall and F1 at the default cutoff. The preferred model depends on the cost of missing a high-demand session versus sending an unnecessary alert.

[Validation metrics](Reports/clf_validation.csv) · [Test metrics](Reports/clf_test.csv)

### Next-day demand

![Validation RMSE for the seven-day mean, four matching weekdays and previous week](Reports/images/daily-validation.png)

The seven-day mean won on validation, but missed large swings. Errors exceeded 500 units on 19 of 48 test days. Treat this as a reference for planning. A forecast for staffing decisions needs further evaluation.

[Validation metrics](Reports/daily_validation.csv) · [Test metrics](Reports/daily_test.csv) · [Daily predictions](Reports/daily.csv)

## How the project avoids future information

1. **Clean the records.** Remove 13 duplicate rows and 47 nonpositive sessions from 72,856 raw records. Retain unusual positive values for review.
2. **Build inputs available at session start.** Encode company, location, charger type and time. Count only sessions that ended strictly before the new start when calculating charger history. Exclude current demand, duration and end time from predictors.
3. **Split chronologically.** After excluding 56 sessions spanning boundaries, use 50,932 training, 10,888 validation and 10,920 test sessions. Fit scaling and encoding on training data only. The 17 inputs produce 35 model columns. Both training classes contain 25,466 sessions.
4. **Select and explain.** Choose the lowest validation RMSE for numeric predictions and highest validation ROC-AUC for classification. Compare permutation importance, SHAP and LIME. The example LIME fits had R² below 0.15, so interpret those weights cautiously.
5. **Forecast one day ahead.** Aggregate demand by completion date and use only earlier days. The usage dashboard groups by start date, so daily totals can differ between views.

## Dashboard gallery

Select an image to inspect the full screenshot. All views use the local Streamlit app and saved project artifacts.

| Session estimate | Daily forecast |
|---|---|
| [![Charger 72 scenario with predicted demand and high-demand score](Reports/images/estimate.png)](Reports/images/estimate.png) | [![Observed and predicted daily network demand](Reports/images/forecast.png)](Reports/images/forecast.png) |
| **Model scores** | **Explanations** |
| [![Validation and test scores displayed separately](Reports/images/scores.png)](Reports/images/scores.png) | [![SHAP, permutation importance and LIME for session demand](Reports/images/explain.png)](Reports/images/explain.png) |

## Reproduce the analysis

| Location | Contents |
|---|---|
| [Data](Data/) | Raw records, cleaned sessions, chronological splits and preprocessing |
| [Notebooks](notebooks/) | Data inspection, cleaning, exploration, feature engineering and original regression experiments |
| [Source](Src/) | Training, session features, explanations, forecasting, chart generation and tests |
| [Models](Models/) | Fitted scikit-learn pipelines with XGBoost and LightGBM, plus forecast history |
| [Dashboard](Dashboard/app.py) | Interactive Streamlit application |
| [Reports](Reports/) | Metrics, explanations, figures, study and offline HTML slides |

To rebuild from raw data, use a separate copy and run notebooks 01–04 in order from the notebooks directory in JupyterLab on Windows. Notebook 05 preserves the original experiments. Starting with the supplied processed inputs, run these commands from the project root.

```bash
python Src/train.py reg
python Src/train.py clf
python Src/explain.py
python Src/forecast.py
python Src/plot_results.py
python Src/check.py
```

Training replaces generated models and metrics. Restart Streamlit to clear cached models. The chart script reads existing CSVs independently. Screenshots are static browser captures. Download [the slides](Reports/Presentation.html) and open them locally in a browser.

See the [performance review and limitations](Reports/Study.md#performance-review-and-limitations) for evaluation trade-offs and suggested next experiments.

