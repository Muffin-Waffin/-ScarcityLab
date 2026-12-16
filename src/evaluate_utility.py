"""Predictive utility evaluation metrics supporting binary and multiclass classification."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize


def evaluate_classifier(
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> dict[str, float]:
    """Fit pipeline on train_df and evaluate predictive utility on held-out test_df."""
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    # Guard against degenerate synthetic-only edge cases
    if y_train.nunique() < 2:
        return {
            "accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
        }

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.classes_)
    n_classes = len(classes)

    if n_classes == 2:
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        roc_val = float(roc_auc_score(y_test, y_prob)) if y_test.nunique() >= 2 else float("nan")
        pr_val = float(average_precision_score(y_test, y_prob)) if y_test.nunique() >= 2 else float("nan")
        return {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": roc_val,
            "pr_auc": pr_val,
        }

    # Multiclass classification: macro-averaged metrics
    y_proba = pipeline.predict_proba(X_test)
    roc_val = float("nan")
    pr_val = float("nan")
    if set(classes).issubset(set(y_test.unique())):
        try:
            roc_val = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro", labels=classes))
        except Exception:
            roc_val = float("nan")
    try:
        y_bin = label_binarize(y_test, classes=classes)
        if y_bin.shape[1] == len(classes):
            pr_val = float(average_precision_score(y_bin, y_proba, average="macro"))
    except Exception:
        pr_val = float("nan")

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_val,
        "pr_auc": pr_val,
    }
