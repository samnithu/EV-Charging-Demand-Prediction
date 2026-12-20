# GUVI audit
Read all 12 pages and inspected the project tree, notebooks, datasets and serialized inputs. Notebooks 01-04 cover preparation and EDA. Notebook 05 records six validation rows through XGBoost, including the baseline. Keep originals unchanged. Missing at audit were LightGBM, model selection, classification, explanations, daily forecasting, dashboard, documentation and slides.


## Completed on 20 December 2026

- Reproduced the six saved validation rows to four decimals. Added LightGBM. Selected XGBoost on minimum validation RMSE. Both session winners include their own training-fitted preprocessing.
- An initial run with pandas output and different worker settings changed XGBoost validation RMSE to 12.1988. The automated selection then tested Random Forest (MAE 9.1821, MSE 152.8029, RMSE 12.3613, R² 0.1955). Restoring notebook 05 settings reproduced 12.1832 for XGBoost and selected it on validation alone. Its test RMSE was 12.7595. The test set was therefore consulted twice. Use a new period for independent confirmation. No model was switched based on test results.
- Compared all seven classifiers by validation ROC-AUC. LightGBM won. Balanced training labels required no oversampling.
- Verified SHAP additivity for both winners. Saved permutation and LIME tables. LIME fit was weak.
- Compared three rolling daily methods and tested the seven-day mean. Test R² near zero limits planning use.
- Delivered five dashboard views, pinned requirements, study report, README and offline slides. Fixed a chart sorting error found by AppTest. Src/check.py passed all data, feature, selection, forecast and dashboard checks. Local Streamlit health endpoint returned ok. No manual browser review or external deployment.
- Preserved notebooks and processed inputs. Notebook 04 was already modified and 05 untracked before this work. No commit or push.

## Portfolio update

- Moved the edited ignore rules to the repository root and removed the empty Src/.gitignorenew file. Verified secret and cache exclusions.
- Captured all five local dashboard views in Chrome and reviewed the screenshots. Generated three validation plots from existing CSVs with Src/plot_results.py.
- Updated README and Reports/Study.md with selection trade-offs, forecast errors, limits of the earlier test reuse and future validation steps. No retraining or split changes.
