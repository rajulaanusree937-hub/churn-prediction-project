"""
train_model.py

Trains and compares two classifiers for churn prediction.
"""

import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_cleaning import load_and_clean_data

# -------------------------------------------------------------------
# Project Paths (Fixed)
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "churnguard_data.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
MODEL_DIR = BASE_DIR / "outputs" / "model"

# -------------------------------------------------------------------

CATEGORICAL_COLS = [
    "gender",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def prepare_features(df: pd.DataFrame):
    """Prepare model features."""

    df = df.copy()

    df["Churn"] = df["Churn"].map(
        {
            "Yes": 1,
            "No": 0,
        }
    )

    df = pd.get_dummies(
        df,
        columns=CATEGORICAL_COLS,
        drop_first=True,
    )

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    return X, y


def evaluate_model(name, model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(f"Accuracy : {acc:.3f}")
    print(f"F1 Score : {f1:.3f}")
    print(f"ROC AUC  : {auc:.3f}")

    print("\nClassification Report\n")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Stay", "Churn"],
        )
    )

    return {
        "name": name,
        "model": model,
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def plot_feature_importance(model, feature_names, model_name):

    estimator = (
        model.named_steps["clf"]
        if isinstance(model, Pipeline)
        else model
    )

    if hasattr(estimator, "coef_"):
        importance = estimator.coef_[0]

    elif hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_

    else:
        return

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    )

    imp_df["abs_importance"] = imp_df["importance"].abs()

    imp_df = (
        imp_df.sort_values(
            "abs_importance",
            ascending=False,
        )
        .head(10)
    )

    plt.figure(figsize=(7, 5))

    colors = [
        "#d62728" if x > 0 else "#2ca02c"
        for x in imp_df["importance"]
    ]

    plt.barh(
        imp_df["feature"],
        imp_df["importance"],
        color=colors,
    )

    plt.xlabel("Importance")
    plt.title(f"Top 10 Features - {model_name}")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "feature_importance.png",
        dpi=150,
    )

    plt.close()
def main():

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    df = load_and_clean_data(DATA_PATH)

    print("Preparing features...")
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Logistic Regression
    log_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    print("\nTraining Logistic Regression...")
    log_reg.fit(X_train, y_train)

    log_reg_result = evaluate_model(
        "Logistic Regression",
        log_reg,
        X_test,
        y_test,
    )

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )

    print("\nTraining Random Forest...")
    rf.fit(X_train, y_train)

    rf_result = evaluate_model(
        "Random Forest",
        rf,
        X_test,
        y_test,
    )

    # Select Best Model
    best = max(
        [log_reg_result, rf_result],
        key=lambda x: x["f1"],
    )

    print("\n" + "=" * 60)
    print(f"Best Model : {best['name']}")
    print(f"F1 Score   : {best['f1']:.3f}")
    print("=" * 60)

    # -----------------------------
    # Confusion Matrix
    # -----------------------------

    plt.figure(figsize=(5, 4))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        best["y_pred"],
        display_labels=["Stay", "Churn"],
        cmap="Blues",
    )

    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=150,
    )

    plt.close()

    # -----------------------------
    # ROC Curve
    # -----------------------------

    plt.figure(figsize=(6, 5))

    ax = plt.gca()

    RocCurveDisplay.from_predictions(
        y_test,
        log_reg_result["y_proba"],
        name="Logistic Regression",
        ax=ax,
    )

    RocCurveDisplay.from_predictions(
        y_test,
        rf_result["y_proba"],
        name="Random Forest",
        ax=ax,
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    plt.title("ROC Curve")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "roc_curve.png",
        dpi=150,
    )

    plt.close()

    # -----------------------------
    # Feature Importance
    # -----------------------------

    plot_feature_importance(
        best["model"],
        X.columns,
        best["name"],
    )

    # -----------------------------
    # Save Model
    # -----------------------------

    with open(MODEL_DIR / "churn_model.pkl", "wb") as f:
        pickle.dump(best["model"], f)

    with open(MODEL_DIR / "feature_columns.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)

    print("\nModel saved successfully.")

    print(MODEL_DIR / "churn_model.pkl")

    print("\nFeature columns saved.")

    print(MODEL_DIR / "feature_columns.pkl")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()