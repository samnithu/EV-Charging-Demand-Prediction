"""Run from the repository root with Anaconda Python."""

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from session import features
from forecast import candidates

d = pd.read_csv(
    "Data/processed/cleaned_charging_records.csv",
    parse_dates=["StartDatetime", "EndDatetime"],
)
saved = joblib.load("Data/processed/prepared_data.joblib")
assert d.shape == (72796, 14)
assert (d.EndDatetime > d.StartDatetime).all()
assert saved["X_train"].shape == (50932, 17)
assert joblib.load("Data/processed/preprocessor.joblib").transform(
    saved["X_val"].iloc[:1]
).shape == (1, 35)
starts = d.StartDatetime.sort_values()
a, b = [starts.iloc[int(len(d) * p)] for p in [0.70, 0.85]]
for key, frame in zip(
    ["train", "val", "test"],
    [
        d[d.EndDatetime < a],
        d[(d.StartDatetime >= a) & (d.EndDatetime < b)],
        d[d.StartDatetime >= b],
    ],
):
    assert len(frame) == len(saved["X_" + key])
    y = saved[f"y_{key}_reg"]
    assert np.array_equal(y >= saved["demand_threshold"], saved[f"y_{key}_clf"])
    np.testing.assert_allclose(np.sort(y), np.sort(frame.Demand))
    frame = frame.sort_values("StartDatetime")
    for idx in np.flatnonzero(~frame.StartDatetime.duplicated(keep=False))[:30]:
        row = frame.iloc[idx]
        if saved["X_" + key].iloc[idx].ChargerPastSessions:
            pd.testing.assert_frame_equal(
                features(d, row.ChargerID, row.StartDatetime),
                saved["X_" + key].iloc[[idx]].reset_index(drop=True),
                check_dtype=False,
            )
for tag, metric in [("reg", "RMSE"), ("clf", "ROC_AUC"), ("daily", "RMSE")]:
    v = pd.read_csv(f"Reports/{tag}_validation.csv")
    t = pd.read_csv(f"Reports/{tag}_test.csv")
    assert t.Model[0] == v.sort_values(metric, ascending=tag != "clf").Model.iloc[0]
daily = pd.read_csv("Reports/daily.csv")
np.testing.assert_allclose(
    candidates(daily.Observed)["Weekly average"][7:], daily.Forecast[7:]
)
print("Data and model checks passed")
app = AppTest.from_file("Dashboard/app.py", default_timeout=30).run()


def check():
    assert not app.exception, app.exception


check()
assert app.metric[0].value == "72,796"
app.multiselect[0].select("apartment").run()
check()
assert app.metric[0].value == "14,031"
for page in app.radio[0].options[1:]:
    print(page)
    app.radio[0].set_value(page).run()
    check()
    if page == "Session estimate":
        app.button[0].click().run()
        check()
        assert len(app.metric) == 3
    if page in ["Model scores", "Explanations"]:
        for option in app.selectbox[0].options:
            app.selectbox[0].select(option).run()
            check()
            assert len(app.dataframe) == 2
print("Dashboard checks passed")
