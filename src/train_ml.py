import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def train():

    df = pd.read_csv(DATA / "ml_features.csv")

    metadata = [
        "window_id",
        "recording_id",
        "group_id",
        "scenario_id",
        "label",
        "start_time",
        "end_time"
    ]

    X = df.drop(columns=metadata)

    # Exclude suspect or receiver-generated
    # interference indicators from the baseline.
    excluded = [
        c for c in X.columns
        if any(
            keyword in c.lower()
            for keyword in [
                "snr",
                "doppler",
                "jammingstate",
                "jamind"
            ]
        )
    ]

    X = X.drop(columns=excluded)
    X = X.replace([np.inf, -np.inf], np.nan)

    y = df["label"]
    groups = df["group_id"]

    print("ML features used:", X.shape[1])
    print("Excluded features:", len(excluded))

    # Group-level stratification to ensure
    # all classes appear in each partition.
    group_df = df[
        ["group_id", "label"]
    ].drop_duplicates()

    rng = np.random.default_rng(42)

    train_groups = []
    val_groups = []
    test_groups = []

    for label, subset in group_df.groupby("label"):

        ids = rng.permutation(
            subset["group_id"].to_numpy()
        )

        n_test = max(1, round(len(ids) * 0.2))

        test_groups.extend(ids[:n_test])
        val_groups.extend(ids[n_test:n_test + 1])
        train_groups.extend(ids[n_test + 1:])

    train_idx = np.flatnonzero(
        groups.isin(train_groups)
    )

    val_idx = np.flatnonzero(
        groups.isin(val_groups)
    )

    test_idx = np.flatnonzero(
        groups.isin(test_groups)
    )

    assert not set(train_groups) & set(test_groups)
    assert not set(train_groups) & set(val_groups)
    assert not set(val_groups) & set(test_groups)

    np.savez(
        DATA / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        window_ids=df["window_id"].to_numpy()
    )

    print("\nTrain windows:", len(train_idx))
    print("Validation windows:", len(val_idx))
    print("Test windows:", len(test_idx))

    print("Train groups:", len(train_groups))
    print("Validation groups:", len(val_groups))
    print("Test groups:", len(test_groups))

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    candidates = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=6,
                random_state=42
            ))
        ])
    }

    results = []
    best_model = None
    best_name = None
    best_score = -1

    for name, model in candidates.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        scores = {
            "model": name,
            "accuracy": float(
                accuracy_score(y_val, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_val, predictions)
            ),
            "macro_f1": float(
                f1_score(
                    y_val, predictions,
                    average="macro"
                )
            )
        }

        results.append(scores)

        print(scores)

        if scores["macro_f1"] > best_score:
            best_score = scores["macro_f1"]
            best_model = model
            best_name = name

    # Evaluate selected model on untouched test groups
    predictions = best_model.predict(X_test)

    test_results = {
        "model": best_name,
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro")
        )
    }

    labels = sorted(y.unique())

    print("\nValidation comparison:")
    print(pd.DataFrame(results).to_string(index=False))

    print("\nBest model:", best_name)
    print("\nTest results:")
    print(test_results)

    print("\nClassification report:")
    print(classification_report(
        y_test, predictions,
        labels=labels,
        zero_division=0
    ))

    cm = confusion_matrix(
        y_test, predictions, labels=labels
    )

    pd.DataFrame(
        cm, index=labels, columns=labels
    ).to_csv(REPORTS / "ml_confusion_matrix.csv")

    pd.DataFrame(results).to_csv(
        REPORTS / "ml_validation_results.csv",
        index=False
    )

    with open(REPORTS / "ml_test_results.json", "w") as f:
        json.dump(test_results, f, indent=4)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": X.columns.tolist(),
            "excluded_columns": excluded
        },
        MODELS / "best_ml_model.joblib"
    )

    pd.DataFrame({
        "window_id": df.iloc[test_idx]["window_id"],
        "group_id": groups.iloc[test_idx],
        "actual": y_test,
        "predicted": predictions
    }).to_csv(
        REPORTS / "ml_predictions.csv",
        index=False
    )

    print("\nML training completed.")
    print("Model and evaluation reports saved.")


if __name__ == "__main__":
    train()
