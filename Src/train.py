"""Run one supervised task at a time from the project root."""

import sys
import joblib
import pandas as pd
import numpy as np
from sklearn import metrics as m
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    RandomForestClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

tree = dict(max_depth=10, min_samples_leaf=20, random_state=42)
forest = dict(
    n_estimators=100, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=-1
)
boost = dict(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
light = dict(
    n_estimators=120,
    learning_rate=0.05,
    num_leaves=24,
    min_child_samples=40,
    random_state=42,
    n_jobs=4,
    verbosity=-1,
)
models = {
    "reg": {
        "Baseline": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(**tree),
        "Random Forest": RandomForestRegressor(**forest),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": XGBRegressor(**boost),
        "LightGBM": LGBMRegressor(**light),
    },
    "clf": {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(**tree),
        "Random Forest": RandomForestClassifier(**(forest | dict(n_jobs=4))),
        "KNN": KNeighborsClassifier(31, n_jobs=4),
        "SVM (linear)": LinearSVC(dual=False, random_state=42),
        "XGBoost": XGBClassifier(**(boost | dict(n_jobs=4))),
        "LightGBM": LGBMClassifier(**light),
    },
}


def errors(y, p):
    return dict(
        MAE=m.mean_absolute_error(y, p),
        MSE=m.mean_squared_error(y, p),
        RMSE=m.root_mean_squared_error(y, p),
        R2=m.r2_score(y, p),
    )


def evaluate(pipe, d, task, split):
    x, y = d["X_" + split], d[f"y_{split}_{task}"]
    p = pipe.predict(x)
    if task == "reg":
        return errors(y, p)
    score = (
        pipe.predict_proba(x)[:, 1]
        if hasattr(pipe, "predict_proba")
        else pipe.decision_function(x)
    )
    return dict(
        Accuracy=m.accuracy_score(y, p),
        Precision=m.precision_score(y, p),
        Recall=m.recall_score(y, p),
        F1=m.f1_score(y, p),
        ROC_AUC=m.roc_auc_score(y, score),
    )


def run(task):
    d = joblib.load("Data/processed/prepared_data.joblib")
    pre = joblib.load("Data/processed/preprocessor.joblib")
    assert [len(d["X_" + s]) for s in ["train", "val", "test"]] == [50932, 10888, 10920]
    assert np.isclose(d["y_train_reg"].median(), d["demand_threshold"])
    print(d["y_train_clf"].value_counts())
    rows = []
    best = np.inf
    for name, model in models[task].items():
        pipe = make_pipeline(
            (
                clone(pre)
                .set_params(cat__sparse_output=False)
                .set_output(transform="pandas")
                if task == "clf" or name == "LightGBM"
                else clone(pre)
            ),
            model,
        )
        pipe.fit(d["X_train"], d["y_train_" + task])
        metrics = evaluate(pipe, d, task, "val")
        rows.append(dict(Model=name, **metrics))
        print(name, metrics, flush=True)
        loss = metrics["RMSE"] if task == "reg" else -metrics["ROC_AUC"]
        if loss < best:
            best, winner, selected = loss, name, pipe
    pd.DataFrame(rows).to_csv(f"Reports/{task}_validation.csv", index=False)
    joblib.dump(selected, f"Models/{task}.joblib", compress=3)
    saved = joblib.load(f"Models/{task}.joblib")
    result = dict(Model=winner, **evaluate(saved, d, task, "test"))
    print("Test", result)
    pd.DataFrame([result]).to_csv(f"Reports/{task}_test.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
