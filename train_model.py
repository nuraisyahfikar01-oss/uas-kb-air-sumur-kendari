import json
import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    os.makedirs("artifacts", exist_ok=True)

    df = pd.read_csv("Data/water_potability.csv")
    feature_cols = [c for c in df.columns if c != "Potability"]
    X = df[feature_cols]
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe_lgbm = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42,
            verbose=-1,
        )),
    ])

    pipe_ridge = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RidgeClassifier(alpha=1.0, random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    summary = {}

    for name, pipe in [("LightGBM", pipe_lgbm), ("Ridge Classifier", pipe_ridge)]:
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred).tolist()

        summary[name] = {
            "cv_accuracy": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "cv_precision": round(float(np.mean(cv_res["test_precision"])), 4),
            "cv_recall": round(float(np.mean(cv_res["test_recall"])), 4),
            "cv_f1": round(float(np.mean(cv_res["test_f1"])), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "confusion_matrix": cm,
        }

    joblib.dump(pipe_lgbm, "artifacts/lgbm_model.joblib")
    joblib.dump(pipe_ridge, "artifacts/ridge_model.joblib")
    with open("artifacts/metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Selesai! Model dan metrik tersimpan di folder artifacts/.")


if __name__ == "__main__":
    main()
