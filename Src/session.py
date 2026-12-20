import pandas as pd
import numpy as np


def features(records, charger, start):
    # Use only completed sessions. Charger attributes are fixed in this dataset.
    history = records[(records.ChargerID == charger) & (records.EndDatetime < start)]
    if history.empty:
        raise ValueError("No prior records for this charger")
    row = history.iloc[-1][["ChargerCompany", "Location", "ChargerType"]].to_dict()
    h = start.hour
    row.update(
        Hour=h,
        Day=start.day,
        Month=start.month,
        DayOfWeek=start.weekday(),
        IsWeekend=int(start.weekday() >= 5),
        TimeOfDay=(
            "Morning"
            if 6 <= h < 12
            else "Afternoon" if 12 <= h < 17 else "Evening" if 17 <= h < 21 else "Night"
        ),
    )
    for key, period in [("Hour", 24), ("DayOfWeek", 7), ("Month", 12)]:
        angle = 2 * np.pi * row[key] / period
        row[key + "_sin"] = np.sin(angle)
        row[key + "_cos"] = np.cos(angle)
    row.update(
        ChargerPastSessions=len(history), ChargerPastAvgDemand=history.Demand.mean()
    )
    return pd.DataFrame([row])
