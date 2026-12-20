# EV Charging Demand Prediction and Usage Pattern Analysis

The GUVI project estimates session demand, flags high demand and forecasts network totals. Open PowerShell in the project root to run the dashboard with the installed Anaconda Python.

```powershell
& "$HOME/anaconda3/python.exe" -m streamlit run Dashboard/app.py
```

Follow the local URL. Filter Usage by start date, company, type and location. In Session estimate choose a site category, charger and time. Daily forecast provides a downloadable series. Model scores and Explanations show evaluation and interpretation.

## Reproduce from the prepared data

Tested with Anaconda Python 3.14.6 on Windows. In an activated Anaconda prompt run the following from the project root. Dependencies are already installed on this machine. Load only trusted joblib files.

```text
python -m pip install -r requirements.txt
python Src/train.py reg
python Src/train.py clf
python Src/explain.py
python Src/forecast.py
python Src/check.py
python -m streamlit run Dashboard/app.py
```

Training regenerates Models and Reports outputs and scores the selected models on the same historical test period. Keep these scores for reporting only. Restart Streamlit after retraining to clear cached models.

Data/Raw/ChargingRecords.csv supplies the source. Data/processed includes the cleaned CSV, splits and preprocessor. To rebuild these inputs work in a separate copy and run notebooks 01–04 from the notebooks directory using JupyterLab on Windows. Notebook 05 preserves the original regression results. The scripts continue it independently.

- [Study report](Reports/Study.md) covers methods, findings and limitations.
- [Offline presentation](Reports/Presentation.html) opens in a browser. Scroll or use arrow keys.
- [Audit and run log](PROJECT_PROGRESS.md) records the additional regression test.
- Reports contains full-precision comparison tables, explanations and forecasts. Models/reg.joblib and Models/clf.joblib include preprocessing. Models/daily.joblib holds the chosen rule and recent history.

