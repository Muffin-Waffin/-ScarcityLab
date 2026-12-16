"""Data quality, invalid-record, duplicate, and privacy/memorisation checks (Section 5.5)."""

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from src.preprocessing import build_feature_preprocessor, get_feature_types


def evaluate_quality_and_privacy(
    real_train_df: pd.DataFrame,
    real_test_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str,
) -> dict[str, float]:
    """Check invalid records, duplicates, and nearest-neighbour memorisation (DCR)."""
    if synth_df.empty:
        return {}

    numeric_cols, categorical_cols = get_feature_types(real_train_df, target_col)

    # 1. Invalid / out-of-range checks (with 1e-6 float tolerance & normalized category strings)
    invalid_mask = pd.Series(False, index=synth_df.index)
    for col in numeric_cols:
        col_min = float(real_train_df[col].min()) - 1e-6
        col_max = float(real_train_df[col].max()) + 1e-6
        s_num = pd.to_numeric(synth_df[col], errors="coerce")
        invalid_mask |= (s_num < col_min) | (s_num > col_max) | s_num.isna()

    for col in categorical_cols:
        valid_cats = set(real_train_df[col].astype(str).str.strip().unique())
        invalid_mask |= ~synth_df[col].astype(str).str.strip().isin(valid_cats)

    invalid_rate = float(invalid_mask.mean())

    # 2. Duplicate checks (internal synthetic duplicates + exact matches to real training rows)
    synth_dup_rate = float(synth_df.duplicated().mean())

    common_cols = list(real_train_df.columns)
    real_tuples = set(real_train_df[common_cols].astype(str).itertuples(index=False, name=None))
    synth_tuples = list(synth_df[common_cols].astype(str).itertuples(index=False, name=None))
    exact_match_rate = float(np.mean([row in real_tuples for row in synth_tuples]))

    # 3. Distance to Closest Record (DCR) in standardized feature space
    preprocessor = build_feature_preprocessor(real_train_df, target_col)
    X_real_train = preprocessor.fit_transform(real_train_df.drop(columns=[target_col]))
    X_real_test = preprocessor.transform(real_test_df.drop(columns=[target_col]))
    X_synth = preprocessor.transform(synth_df.drop(columns=[target_col]))

    dcr_train = pairwise_distances(X_synth, X_real_train, metric="euclidean").min(axis=1)
    dcr_test = pairwise_distances(X_synth, X_real_test, metric="euclidean").min(axis=1)

    dcr_train_median = float(np.median(dcr_train))
    dcr_train_p05 = float(np.percentile(dcr_train, 5))
    dcr_test_median = float(np.median(dcr_test))
    dcr_test_p05 = float(np.percentile(dcr_test, 5))

    # Ratio < 1.0 indicates synthetic points are closer to training records than to unseen test records
    dcr_median_ratio = float(dcr_train_median / (dcr_test_median + 1e-12))

    return {
        "invalid_record_rate": invalid_rate,
        "synth_internal_dup_rate": synth_dup_rate,
        "exact_real_match_rate": exact_match_rate,
        "dcr_train_median": dcr_train_median,
        "dcr_train_p05": dcr_train_p05,
        "dcr_test_median": dcr_test_median,
        "dcr_test_p05": dcr_test_p05,
        "dcr_train_to_test_ratio": dcr_median_ratio,
    }
