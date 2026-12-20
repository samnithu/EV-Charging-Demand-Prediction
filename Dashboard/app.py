"""Local dashboard. Run from the project root."""

import sys
from pathlib import Path
from datetime import time
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))
from session import features

st.set_page_config(page_title="EV demand desk", layout="wide")


@st.cache_data
def records():
    return pd.read_csv(
        ROOT / "Data/processed/cleaned_charging_records.csv",
        parse_dates=["StartDatetime", "EndDatetime"],
    )


@st.cache_resource
def model(task):
    return joblib.load(ROOT / f"Models/{task}.joblib")


def report(name):
    return pd.read_csv(ROOT / f"Reports/{name}.csv")


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items.items()):
        col.metric(label, value, border=True)


d = records()
st.sidebar.title("EV demand desk")
page = st.sidebar.radio(
    "Workspace",
    ["Usage", "Session estimate", "Daily forecast", "Model scores", "Explanations"],
)
st.sidebar.caption("Historical study · September 2021 to September 2022")
teal = "#008777"
if page == "Usage":
    st.title("Charging activity")
    st.caption("Explore sessions by start time. These filters apply to this view only.")
    f = d
    for field in ["Location", "ChargerType", "ChargerCompany"]:
        values = st.sidebar.multiselect(field, sorted(d[field].unique()))
        if values:
            f = f[f[field].isin(values)]
    lo, hi = d.StartDatetime.min().date(), d.StartDatetime.max().date()
    dates = st.sidebar.date_input("Start dates", (lo, hi), min_value=lo, max_value=hi)
    if len(dates) != 2:
        st.info("Choose an end date.")
        st.stop()
    f = f[
        (f.StartDatetime >= pd.Timestamp(dates[0]))
        & (f.StartDatetime < pd.Timestamp(dates[1]) + pd.Timedelta(days=1))
    ]
    if f.empty:
        st.info("No sessions match. Clear a filter or extend the date range.")
        st.stop()
    hours = f.groupby(f.StartDatetime.dt.hour).size().reindex(range(24), fill_value=0)
    metrics(
        {
            "Sessions": f"{len(f):,}",
            "Total demand": f"{f.Demand.sum():,.0f}",
            "Mean per session": f"{f.Demand.mean():.2f}",
            "Peak start hour": f"{hours.idxmax():02}:00",
        }
    )
    st.subheader("Daily demand by session start")
    st.area_chart(
        f.set_index("StartDatetime").Demand.resample("D").sum(), color=teal, height=240
    )
    left, right = st.columns(2)
    left.subheader("Starts by hour")
    left.bar_chart(hours.rename("Sessions"), color=teal, x_label="Hour", height=300)
    right.subheader("Demand by charger group")
    group = right.selectbox(
        "Group by", ["Location", "ChargerType", "ChargerCompany", "ChargerID"]
    )
    right.dataframe(
        f.groupby(group)
        .Demand.agg(["size", "sum", "mean"])
        .sort_values("sum", ascending=False),
        height=230,
    )
elif page == "Session estimate":
    st.title("Estimate a charging session")
    st.caption(
        "Scenario after the last recorded day. History stays frozen at 30 September 2022."
    )
    loc = st.selectbox("Location", sorted(d.Location.unique()))
    charger = st.selectbox(
        "Charger ID", sorted(d.loc[d.Location == loc, "ChargerID"].unique())
    )
    first = d.EndDatetime.max().normalize() + pd.Timedelta(days=1)
    date = st.date_input("Scenario date", first, min_value=first)
    hour = st.time_input("Start time", time(18))
    x = features(d, charger, pd.Timestamp.combine(date, hour))
    r = x.iloc[0]
    st.write(
        f"Company {r.ChargerCompany} · Type {r.ChargerType} · {r.ChargerPastSessions} completed sessions · Historical mean {r.ChargerPastAvgDemand:.2f}"
    )
    if st.button("Estimate demand", type="primary"):
        amount = model("reg").predict(x)[0]
        prob = model("clf").predict_proba(x)[0, 1]
        metrics(
            {
                "Demand": f"{amount:.2f}",
                "High demand score": f"{prob:.1%}",
                "Classification": "High" if prob >= 0.5 else "Normal",
            }
        )
        st.caption(
            "High means demand of at least 14.215. Independent models can disagree. Estimates become less reliable further from the study period."
        )
elif page == "Daily forecast":
    st.title("Network demand at completion")
    t = report("daily").set_index("Date")
    result = report("daily_test").iloc[0]
    metrics(
        {
            "1 Oct 2022 estimate": f"{t.Forecast.iloc[-1]:,.1f}",
            "Test MAE": f"{result.MAE:.1f}",
            "Test R²": f"{result.R2:.4f}",
        }
    )
    st.write(
        "Each forecast averages the previous seven completed days. Near-zero test R² indicates limited ability to anticipate daily swings."
    )
    st.line_chart(t, color=[teal, "#D17B24"])
    st.download_button("Download daily series", t.to_csv(), "daily.csv")
else:
    task = st.selectbox(
        "Analysis",
        ["Session demand", "High demand"]
        + (["Daily totals"] if page == "Model scores" else []),
    )
    tag = {"Session demand": "reg", "High demand": "clf", "Daily totals": "daily"}[task]
    if page == "Model scores":
        st.title("Model comparison")
        key = "ROC_AUC" if tag == "clf" else "RMSE"
        st.subheader("Validation")
        st.caption("Highest ROC-AUC wins" if tag == "clf" else "Lowest RMSE wins")
        st.dataframe(
            report(tag + "_validation")
            .sort_values(key, ascending=tag != "clf")
            .round(4),
            hide_index=True,
        )
        st.subheader("Selected model on test data")
        st.dataframe(report(tag + "_test").round(4), hide_index=True)
    else:
        st.title("What influenced the model?")
        t = report(tag + "_importance").set_index("Feature")
        st.caption(
            "512 validation sessions. SHAP measures contributions in demand units for regression and log odds for classification."
        )
        st.bar_chart(t.MeanAbsSHAP.head(8), horizontal=True, color=teal, sort=False)
        st.write(
            "Importance shows the RMSE increase or ROC-AUC drop after shuffling one input. Local SHAP describes validation row 3,859 (zero-based)."
        )
        st.dataframe(t.round(4))
        st.subheader("LIME for the same session")
        st.warning(
            "Weak local fit (R² below 0.15). Treat these weights cautiously. Numeric conditions use standardized values."
        )
        st.dataframe(report(tag + "_lime").round(4), hide_index=True)
