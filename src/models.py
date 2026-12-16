"""Downstream supervised classification models (Section 5.4)."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd
from xgboost import XGBClassifier

from src.preprocessing import build_feature_preprocessor


def build_classifier(
    model_name: str,
    train_df: pd.DataFrame,
    target_col: str,
    random_seed: int = 42,
) -> Pipeline:
    """Build an unfitted sklearn Pipeline (preprocessor + classifier)."""
    preprocessor = build_feature_preprocessor(train_df, target_col)

    if model_name == "logistic_regression":
        clf = LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
            class_weight=None,
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            random_state=random_seed,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        clf = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown classifier: {model_name}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
