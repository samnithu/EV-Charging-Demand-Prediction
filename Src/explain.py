"""Explain the selected estimators on a fixed validation sample."""

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance


def explain(task):
    d = joblib.load("Data/processed/prepared_data.joblib")
    pre, model = joblib.load(f"Models/{task}.joblib").steps
    pre, model = pre[1], model[1]
    names = pre.get_feature_names_out()
    x = pd.DataFrame(pre.transform(d["X_val"]), columns=names).sample(
        512, random_state=42
    )
    y = (
        d["y_val_" + task].to_numpy()[x.index]
        if task == "reg"
        else d["y_val_" + task].loc[x.index]
    )
    clf = task == "clf"
    data = x if clf else x.values
    imp = permutation_importance(
        model,
        data,
        y,
        n_repeats=5,
        random_state=42,
        scoring="roc_auc" if clf else "neg_root_mean_squared_error",
    )
    sv = shap.TreeExplainer(model)(data)
    raw = model.predict(data, raw_score=True) if clf else model.predict(data)
    np.testing.assert_allclose(sv.base_values + sv.values.sum(axis=1), raw, atol=0.001)
    out = pd.DataFrame(
        dict(
            Feature=names,
            Importance=imp.importances_mean,
            MeanAbsSHAP=np.abs(sv.values).mean(0),
            LocalSHAP=sv.values[0],
        )
    ).sort_values("MeanAbsSHAP", ascending=False)
    print(task, out.head())
    out.to_csv(f"Reports/{task}_importance.csv", index=False)
    lime = LimeTabularExplainer(
        np.asarray(pre.transform(d["X_train"])),
        feature_names=list(names),
        categorical_features=[i for i, n in enumerate(names) if n.startswith("cat__")],
        mode="classification" if clf else "regression",
        random_state=42,
    )

    def predict(a):
        return (
            model.predict_proba(pd.DataFrame(a, columns=names))
            if clf
            else model.predict(a)
        )

    local = lime.explain_instance(
        x.values[0], predict, num_features=8, num_samples=5000
    )
    pd.DataFrame(local.as_list(), columns=["Condition", "Weight"]).to_csv(
        f"Reports/{task}_lime.csv", index=False
    )
    print(
        "validation row",
        d["X_val"].index.get_loc(x.index[0]) if clf else x.index[0],
        "fit",
        local.score,
        "prediction",
        predict(x.values[:1]),
    )


if __name__ == "__main__":
    for task in ["reg", "clf"]:
        explain(task)
