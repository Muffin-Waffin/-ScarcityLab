"""SHAP-based explainability and feature-importance comparison (Section 5.6)."""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def compute_shap_importance(
    fitted_pipeline: Pipeline,
    background_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    target_col: str,
    model_name: str,
    max_samples: int = 200,
) -> pd.DataFrame:
    """Compute mean |SHAP| feature importance on eval_df using a fitted pipeline."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]

    X_bg = preprocessor.transform(background_df.drop(columns=[target_col]).iloc[:max_samples])
    X_eval = preprocessor.transform(eval_df.drop(columns=[target_col]).iloc[:max_samples])
    feature_names = list(preprocessor.get_feature_names_out())

    if model_name == "logistic_regression":
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_vals = explainer.shap_values(X_eval)
    else:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_eval)

    # Handle binary classification output shapes across SHAP / sklearn versions:
    # - list of 2 arrays [class_0, class_1] -> take class_1
    # - 3D array (n_samples, n_features, 2) -> take [:, :, 1]
    # - 2D array (n_samples, n_features) -> use directly
    if isinstance(shap_vals, list):
        vals = np.asarray(shap_vals[1])
    else:
        vals = np.asarray(shap_vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]

    mean_abs = np.mean(np.abs(vals), axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return importance_df
