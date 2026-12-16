"""Data quality, invalid-record, duplicate, and empirical privacy/memorisation diagnostics."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from src.preprocessing import build_feature_preprocessor, get_feature_types


def _normalize_for_exact_match(df: pd.DataFrame, cols: list[str]) -> list[tuple[str, ...]]:
    """Normalize numeric floats and stripped strings consistently before exact-row comparison."""
    work = df[cols].copy()
    for col in cols:
        if pd.api.types.is_numeric_dtype(work[col]):
            work[col] = pd.to_numeric(work[col], errors="coerce").round(6).astype(str)
        else:
            work[col] = work[col].astype(str).str.strip()
    return list(work.itertuples(index=False, name=None))


def evaluate_quality_and_privacy(
    real_train_df: pd.DataFrame,
    real_test_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Check schema/range validity, duplicates, and nearest-neighbour memorisation (DCR)."""
    if synth_df.empty:
        return {}

    numeric_cols, categorical_cols = get_feature_types(real_train_df, target_col)
    total_synth = int(len(synth_df))

    # 1. Schema & out-of-range validity checks (report counts + rate)
    missing_cols = [c for c in real_train_df.columns if c not in synth_df.columns]
    invalid_mask = pd.Series(False, index=synth_df.index)
    if missing_cols:
        invalid_mask[:] = True
    else:
        for col in numeric_cols:
            col_min = float(real_train_df[col].min()) - 1e-6
            col_max = float(real_train_df[col].max()) + 1e-6
            s_num = pd.to_numeric(synth_df[col], errors="coerce")
            invalid_mask |= (s_num < col_min) | (s_num > col_max) | s_num.isna()

        for col in categorical_cols:
            valid_cats = set(real_train_df[col].astype(str).str.strip().unique())
            invalid_mask |= ~synth_df[col].astype(str).str.strip().isin(valid_cats)

    invalid_count = int(invalid_mask.sum())
    valid_count = int(total_synth - invalid_count)
    invalid_rate = float(invalid_count / max(1, total_synth))

    # 2. Duplicate checks (source baseline + internal synthetic duplicates + exact training matches)
    real_dup_rate = float(real_train_df.duplicated().mean())
    synth_dup_rate = float(synth_df.duplicated().mean())

    common_cols = [c for c in real_train_df.columns if c in synth_df.columns]
    real_tuples = set(_normalize_for_exact_match(real_train_df, common_cols))
    synth_tuples = _normalize_for_exact_match(synth_df, common_cols)
    exact_match_rate = float(np.mean([row in real_tuples for row in synth_tuples]))

    feature_cols = [c for c in common_cols if c != target_col]
    real_feat_tuples = set(_normalize_for_exact_match(real_train_df, feature_cols)) if feature_cols else set()
    synth_feat_tuples = _normalize_for_exact_match(synth_df, feature_cols) if feature_cols else []
    exact_feature_match_rate = (
        float(np.mean([row in real_feat_tuples for row in synth_feat_tuples]))
        if synth_feat_tuples
        else exact_match_rate
    )

    # 3. Distance to Closest Record (DCR) in standardized feature space (features only)
    preprocessor = build_feature_preprocessor(real_train_df, target_col)
    drop_cols = [target_col] if (target_col is not None and target_col in real_train_df.columns) else []
    X_real_train = preprocessor.fit_transform(real_train_df.drop(columns=drop_cols))
    X_real_test = preprocessor.transform(real_test_df.drop(columns=drop_cols))
    X_synth = preprocessor.transform(synth_df.drop(columns=drop_cols))

    dcr_train = pairwise_distances(X_synth, X_real_train, metric="euclidean").min(axis=1)
    dcr_test = pairwise_distances(X_synth, X_real_test, metric="euclidean").min(axis=1)

    dcr_train_median = float(np.median(dcr_train))
    dcr_train_p05 = float(np.percentile(dcr_train, 5))
    dcr_test_median = float(np.median(dcr_test))
    dcr_test_p05 = float(np.percentile(dcr_test, 5))

    # Ratio < 1.0 indicates synthetic points sit closer to training rows than to unseen reference rows
    dcr_median_ratio = float(dcr_train_median / (dcr_test_median + 1e-12))

    return {
        "total_synth_records": total_synth,
        "valid_record_count": valid_count,
        "invalid_record_count": invalid_count,
        "invalid_record_rate": invalid_rate,
        "real_train_internal_dup_rate": real_dup_rate,
        "synth_internal_dup_rate": synth_dup_rate,
        "exact_real_match_rate": exact_match_rate,
        "exact_feature_match_rate": exact_feature_match_rate,
        "dcr_train_median": dcr_train_median,
        "dcr_train_p05": dcr_train_p05,
        "dcr_test_median": dcr_test_median,
        "dcr_test_p05": dcr_test_p05,
        "dcr_train_to_test_ratio": dcr_median_ratio,
    }
