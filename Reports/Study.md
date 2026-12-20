# EV charging study

## Network usage

Across 2,118 chargers, 18:00–18:59 had the most starts (6,502), followed by 17:00 (6,353) and 19:00 (5,500). Review availability during this window. Counts alone cannot establish congestion without queues, outages and installed capacity.

Apartments accounted for 263,086 demand units across 14,031 sessions. Public areas recorded slightly more sessions (14,075) but lower total demand (251,927.07). Type 1 averaged 18.95 units against 17.06 for type 0. Companies 1 and 0 averaged 17.89 and 16.69. These differences reflect the observed mix of users and sites. The brief does not specify a physical unit.

## From records to prediction

Notebook 02 removed 13 duplicates from 72,856 records and excluded 47 sessions with nonpositive elapsed time. The cleaned table has 72,796 rows and 14 columns. Unusual positive observations were retained, including demand up to 97. Long sessions merit source review. Full-period exploratory summaries do not supply fitted statistics.

Notebook 04 encodes company, location, type and time band as indicator columns. Scaling keeps numeric distances comparable for KNN and the linear SVM. Sine and cosine keep adjacent hours close across midnight. Two history features count completed sessions and average their demand for that charger only when the end precedes the new start. Unseen chargers start at zero in the notebook. The dashboard offers previously observed chargers only.

The 17 inputs become 35 columns. Duration, end time, user ID, charger ID and current demand are excluded. Src/session.py reconstructs these inputs. Validation simulates sequential predictions as outcomes arrive. The dashboard freezes history after September 2022.

Cutoffs are 2 July 2022 at 15:29:35 and 13 August 2022 at 13:37:47. Excluding 56 sessions crossing boundaries leaves 50,932 training, 10,888 validation and 10,920 test rows. Each pipeline fits a fresh preprocessor on training rows only. The training median of 14.215 defines high demand inclusively. Each training class has 25,466 examples, so resampling was unnecessary.

## Model selection

Src/train.py compares each candidate against validation data. The mean baseline tests whether extra complexity helps. A tree learns splits, a forest averages trees, and boosting adds trees that correct earlier errors. RMSE penalizes large errors more strongly than MAE. MSE uses squared units. R² compares squared error against the observed mean.

[Regression validation](reg_validation.csv) places XGBoost at 12.1832 RMSE, Random Forest at 12.1881 and LightGBM at 12.1930. The gap is too small to claim a decisive advantage. [XGBoost test](reg_test.csv) gives MAE 9.8412, MSE 162.8049, RMSE 12.7595 and R² 0.1428. Individual estimates have substantial uncertainty. See the [run log](../PROJECT_PROGRESS.md) for the earlier forest test.

[Classification validation](clf_validation.csv) compares logistic regression, a tree, a forest, 31 nearest neighbors, a linear support vector machine and two boosting libraries. ROC-AUC measures ranking across thresholds using SVM margins or positive-class scores. LightGBM led at 0.7696. [Test](clf_test.csv) accuracy was 68.03%, precision 65.63%, recall 72.04%, F1 0.6868 and ROC-AUC 0.7498. Roughly one in three alerts was incorrect and 28% of high sessions were missed. The dashboard uses 0.5 for the high-class decision. Scores have not been calibrated.

## Why predictions change

Src/explain.py samples 512 validation rows with seed 42. Permutation importance measures performance loss after shuffling a column five times. Mean absolute SHAP summarizes typical contribution size. The prior charger average led both models. Shuffling it increased RMSE by 1.846 and lowered ROC-AUC by 0.154. Correlated features can share credit. Associations do not demonstrate causation.

For zero-based validation position 3,859, XGBoost estimated 11.33 and LightGBM assigned a high score of 35.71%. The prior average contributed −2.39 units to the regression estimate. SHAP sums were checked against model outputs (log odds for classification). LIME fits a simpler model around one row using training distributions. Local R² was only 0.126 for regression and 0.146 for classification. Independent perturbations can create unrealistic indicator combinations. Prefer SHAP here.

## Daily totals

Src/forecast.py sums demand on the end date because only then is it observed. The usage chart groups by start. The 365 completion days run from 1 October 2021 to 30 September 2022. Each forecast shifts values before averaging so today's outcome cannot enter its forecast. Only complete calendar days within validation (3 July–12 August) and test (14 August–30 September) are scored. Earlier observed days update history at each step.

The [seven-day mean](daily_validation.csv) won with validation RMSE 482.84 versus 500.24 for four matching weekdays and 558.48 for last week's value. On 48 test days MAE was 489.84, MSE 469801.40, RMSE 685.42 and R² 0.0012. The [next historical estimate](daily.csv) for 1 October 2022 is 3,990.19 with no observed target. The weak result makes this a rough baseline. Evaluate a longer series and known holidays on a new period.

## Performance review and limitations

| Selected method | Validation | Test | Change on later data |
|---|---:|---:|---|
| XGBoost session RMSE | 12.1832 | 12.7595 | 4.7% higher error |
| LightGBM ROC-AUC | 0.7696 | 0.7498 | 0.0198 lower |
| Seven-day mean RMSE | 482.84 | 685.42 | 42.0% higher error |

### What the comparisons support

**Session estimates.** The training-mean baseline scored 14.0168 validation RMSE. XGBoost improved this by 13.1%, but its advantage over Random Forest was less than 0.01 units. The test R² of 0.143 indicates considerable unexplained variation. An earlier preprocessing and worker configuration led to a separate Random Forest test evaluation (RMSE 12.3613). That result was better on this period. Retaining XGBoost follows the original validation rule. Both results are now known, so the same period cannot independently confirm a future model choice.

**Alerts.** LightGBM led Random Forest by about 0.0010 validation ROC-AUC. XGBoost achieved higher validation recall (74.62% versus 71.77%) and F1 (0.7092 versus 0.7005). The median splits observations evenly but does not define a physical capacity limit. Before operational use, define an alert threshold from capacity and false-alarm costs, then tune the decision cutoff on validation data only. A displayed 60% score has no verified calibration guarantee.

**Network forecast.** The [daily predictions](daily.csv) show a median absolute error of 357.94 units and average overprediction of 83.23 units over 48 scored days. On 5 September 2022 the forecast was 3,843.95 while actual completions totalled 1,319.90. This was the largest absolute miss, 2,524.05 units. A trailing average reacts slowly to abrupt changes. The data alone cannot establish the cause of the drop. The next-day estimate for 1 October is outside the observed period and excluded from evaluation.

### What to validate next

1. Collect a later period and compare models across several rolling time windows. The small ranking gaps have no reported confidence intervals. A single year offers limited evidence about recurring annual patterns.
2. Evaluate newly installed chargers separately. Prior demand is the strongest feature, and the dashboard only offers known chargers. Check whether missing history increases error.
3. Compare daily forecasts with models using known calendar effects and planned charger availability. Preserve the one-day horizon, report errors on peak days and keep a final period untouched.
4. Review rare high-demand sessions and unusually long durations against source records. Verify the demand unit and obtain queue and capacity data before estimating infrastructure needs.
