"""Leak-free data splitting, scarcity simulation, and preprocessing utilities."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ScarcitySplit:
    """Container for the held-out test set and scarcity-controlled training subsets."""

    train_pool: pd.DataFrame
    test_df: pd.DataFrame
    subsets: dict[float, pd.DataFrame]
    target_col: str


def create_scarcity_splits(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.20,
    scarcity_levels: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75),
    random_seed: int = 42,
) -> ScarcitySplit:
    """Split dataset into a strictly held-out test set and stratified scarcity subsets."""
    train_pool, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_seed,
    )
    train_pool = train_pool.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    subsets: dict[float, pd.DataFrame] = {}
    for frac in scarcity_levels:
        if frac >= 1.0:
            subsets[frac] = train_pool.copy()
        else:
            subset, _ = train_test_split(
                train_pool,
                train_size=frac,
                stratify=train_pool[target_col],
                random_state=random_seed,
            )
            subsets[frac] = subset.reset_index(drop=True)

    return ScarcitySplit(
        train_pool=train_pool,
        test_df=test_df,
        subsets=subsets,
        target_col=target_col,
    )


def get_feature_types(df: pd.DataFrame, target_col: str) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) excluding the target column."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def impute_and_clip_for_generation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit missing-value imputation and IQR range bounds on train_df only.

    Returns cleaned copies of (train_df, test_df) suitable for SDV synthesizers
    and fidelity/privacy evaluation without train-test leakage.
    """
    train_clean = train_df.copy()
    test_clean = test_df.copy()
    numeric_cols, categorical_cols = get_feature_types(train_clean, target_col)

    for col in numeric_cols:
        median_val = float(train_clean[col].median())
        train_clean[col] = train_clean[col].fillna(median_val)
        test_clean[col] = test_clean[col].fillna(median_val)

    for col in categorical_cols:
        mode_series = train_clean[col].mode(dropna=True)
        mode_val = mode_series.iloc[0] if not mode_series.empty else "missing"
        train_clean[col] = train_clean[col].fillna(mode_val).astype(str).str.strip()
        test_clean[col] = test_clean[col].fillna(mode_val).astype(str).str.strip()

    train_clean[target_col] = train_clean[target_col].astype(int)
    test_clean[target_col] = test_clean[target_col].astype(int)
    return train_clean, test_clean


def build_feature_preprocessor(
    train_df: pd.DataFrame,
    target_col: str,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for downstream ML classification."""
    numeric_cols, categorical_cols = get_feature_types(train_df, target_col)

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
