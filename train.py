"""Train, compare and export the 10-year CHD risk model.

Usage:
    python train.py
"""

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from features import CAT_FEATURES, NUM_FEATURES, TARGET, add_features, normalize_columns

SEED = 42
DATA_PATH = Path("data/framingham.csv")
MODEL_PATH = Path("models/model.bin")

# Screening rule: the chosen threshold must catch at least this share of true
# CHD cases on the validation set.
MIN_RECALL = 0.75

# Leave two cores free so the machine stays responsive during the grid search
DEFAULT_JOBS = max(1, (os.cpu_count() or 1) - 2)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV, normalise names, drop exact duplicates, add features."""
    df = normalize_columns(pd.read_csv(path))
    df = df.drop_duplicates().reset_index(drop=True)
    return add_features(df)


def split_data(df: pd.DataFrame):
    """Stratified 60/20/20 split. Returns train_full (80%), train, val, test."""
    train_full, test = train_test_split(
        df, test_size=0.20, stratify=df[TARGET], random_state=SEED
    )
    train, val = train_test_split(
        train_full, test_size=0.25, stratify=train_full[TARGET], random_state=SEED
    )
    return train_full, train, val, test


def build_pipeline(estimator, num_features=None, cat_features=None) -> Pipeline:
    """Preprocessing and estimator in one object, so fitting never sees held-out data."""
    num = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", num, NUM_FEATURES if num_features is None else num_features),
            ("cat", cat, CAT_FEATURES if cat_features is None else cat_features),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def get_candidates(y) -> dict:
    """Model name -> (estimator, tuning grid)."""
    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())
    return {
        "logistic_regression": (
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=SEED
            ),
            {
                "model__C": [0.01, 0.1, 1, 10],
                "model__penalty": ["l1", "l2"],
                "model__solver": ["liblinear"],
            },
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {
                "model__max_depth": [3, 4, 5, 6],
                "model__min_samples_leaf": [5, 10, 20],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced", random_state=SEED, n_jobs=1
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [4, 6, 8, 12],
                "model__min_samples_leaf": [5, 10, 20],
            },
        ),
        "xgboost": (
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            ),
            {
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [2, 3, 4, 6],
                "model__n_estimators": [100, 200, 400],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }


def tune_models(train, val, n_jobs=DEFAULT_JOBS):
    """Grid-search every candidate with 5-fold CV on the training split.

    Returns (comparison table sorted by CV ROC-AUC, name -> fitted pipeline).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, (estimator, grid) in get_candidates(train[TARGET]).items():
        search = GridSearchCV(
            build_pipeline(estimator), grid, scoring="roc_auc", cv=cv, n_jobs=n_jobs
        )
        search.fit(train, train[TARGET])
        fitted[name] = search.best_estimator_
        val_proba = search.predict_proba(val)[:, 1]
        rows.append(
            {
                "model": name,
                "cv_roc_auc": search.best_score_,
                "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                "val_roc_auc": roc_auc_score(val[TARGET], val_proba),
                "val_pr_auc": average_precision_score(val[TARGET], val_proba),
                "best_params": {
                    key.removeprefix("model__"): value
                    for key, value in search.best_params_.items()
                },
            }
        )
        print(f"  {name}: CV ROC-AUC {search.best_score_:.4f}", flush=True)
    table = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    return table.reset_index(drop=True), fitted


def threshold_table(y_true, proba) -> pd.DataFrame:
    """Precision, recall and F1 for thresholds 0.10 to 0.60 in steps of 0.02."""
    rows = []
    for threshold in np.round(np.arange(0.10, 0.601, 0.02), 2):
        pred = (proba >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
                "flagged": pred.mean(),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, min_recall=MIN_RECALL) -> float:
    """Best F1 among thresholds that reach min_recall (highest recall if none do)."""
    eligible = table[table["recall"] >= min_recall]
    if eligible.empty:
        return float(table.loc[table["recall"].idxmax(), "threshold"])
    return float(eligible.loc[eligible["f1"].idxmax(), "threshold"])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, pred),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_JOBS)
    args = parser.parse_args()

    df = load_data(args.data)
    train_full, train, val, test = split_data(df)
    print(f"Rows: train={len(train)} val={len(val)} test={len(test)}")

    print("Tuning models (5-fold CV on train)...")
    table, fitted = tune_models(train, val, args.n_jobs)
    print("\nModel comparison")
    print(table.to_string(index=False, float_format="{:.4f}".format))

    best_name = table.loc[0, "model"]
    best_pipeline = fitted[best_name]

    val_proba = best_pipeline.predict_proba(val)[:, 1]
    thresholds = threshold_table(val[TARGET], val_proba)
    best_threshold = choose_threshold(thresholds)
    print("\nValidation threshold sweep")
    print(thresholds.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nSelected: {best_name}, threshold {best_threshold:.2f}")

    # Refit the winning configuration on train + val, then score test once
    best_pipeline.fit(train_full, train_full[TARGET])
    test_proba = best_pipeline.predict_proba(test)[:, 1]
    metrics = evaluate(test[TARGET], test_proba, best_threshold)
    print("\nTest set")
    for key in ("roc_auc", "pr_auc", "precision", "recall", "f1"):
        print(f"  {key:<10} {metrics[key]:.4f}")
    print("  confusion matrix [[TN FP] [FN TP]]")
    print(f"  {metrics['confusion_matrix'].tolist()}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "threshold": best_threshold,
            "model_name": best_name,
        },
        args.output,
    )
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
