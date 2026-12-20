"""Forecast demand booked on completion, one day at a time."""

import pandas as pd
import joblib
from train import errors


def candidates(y):
    past = y.shift(1)
    return pd.DataFrame(
        {
            "Last week": y.shift(7),
            "Weekly average": past.rolling(7).mean(),
            "Four matching weekdays": sum(y.shift(k) for k in [7, 14, 21, 28]) / 4,
        }
    )


def run():
    d = pd.read_csv(
        "Data/processed/cleaned_charging_records.csv",
        parse_dates=["StartDatetime", "EndDatetime"],
    )
    starts = d.StartDatetime.sort_values()
    a, b = [starts.iloc[int(len(d) * p)] for p in [0.70, 0.85]]
    print(a, b)
    y = d.set_index("EndDatetime").Demand.resample("D").sum()
    print(y.describe(), (y == 0).sum())
    # Exclude both boundary dates from scoring because they straddle splits.
    pred = candidates(y)
    val = (y.index >= a.ceil("D")) & (y.index < b.floor("D"))
    test = y.index >= b.ceil("D")
    scores = pd.DataFrame(
        [dict(Model=n, **errors(y[val], pred.loc[val, n])) for n in pred]
    )
    winner = scores.loc[scores.RMSE.idxmin(), "Model"]
    print(scores)
    scores.to_csv("Reports/daily_validation.csv", index=False)
    result = dict(Model=winner, **errors(y[test], pred.loc[test, winner]))
    print(result)
    pd.DataFrame([result]).to_csv("Reports/daily_test.csv", index=False)
    future = y.index[-1] + pd.Timedelta(days=1)
    y.loc[future] = float("nan")
    out = pd.DataFrame({"Observed": y, "Forecast": candidates(y)[winner]})
    out.loc[b.ceil("D") :].to_csv("Reports/daily.csv", index_label="Date")
    joblib.dump(dict(method=winner, history=y.iloc[-29:-1]), "Models/daily.joblib")
    print(out.tail())
    print(
        d.groupby(d.StartDatetime.dt.hour).size().nlargest(3),
        d.groupby("Location").Demand.agg(["size", "mean", "sum"]).nlargest(3, "sum"),
    )


if __name__ == "__main__":
    run()
