"""Leak-free data splitting, scarcity simulation, and preprocessing utilities."""

from dataclasses import dataclass, field
from typing import Any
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
    target_col: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditableSplitPlan:
    """Reproducible, auditable split indices preventing any dev/val/test overlap."""

    dev_indices: list[int]
    test_indices: list[int]
    seed: int
    test_size: float
    stratified: bool


def create_auditable_dev_test_split(
    df: pd.DataFrame,
    target_col: str | None = None,
    test_size: float = 0.20,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, AuditableSplitPlan]:
    """Create a reproducible, non-overlapping development/test split with stored indices."""
    indices = np.arange(len(df))
    stratify_arr = None
    stratified = False
    if target_col is not None and target_col in df.columns:
        vc = df[target_col].value_counts()
        if len(vc) >= 2 and int(vc.min()) >= 2:
            stratify_arr = df[target_col]
            stratified = True

    dev_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=stratify_arr,
        random_state=random_seed,
    )
    # Guarantee zero index overlap
    assert len(set(dev_idx).intersection(set(test_idx))) == 0

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    plan = AuditableSplitPlan(
        dev_indices=[int(i) for i in dev_idx],
        test_indices=[int(i) for i in test_idx],
        seed=int(random_seed),
        test_size=float(test_size),
        stratified=stratified,
    )
    return dev_df, test_df, plan


def create_scarcity_splits(
    df: pd.DataFrame,
    target_col: str | None,
    test_size: float = 0.20,
    scarcity_levels: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75),
    random_seed: int = 42,
) -> ScarcitySplit:
    """Split dataset into a strictly held-out test set and stratified scarcity subsets."""
    train_pool, test_df, plan = create_auditable_dev_test_split(
        df, target_col=target_col, test_size=test_size, random_state=random_seed
    ) if False else create_auditable_dev_test_split(
        df, target_col=target_col, test_size=test_size, random_seed=random_seed
    )

    subsets: dict[float, pd.DataFrame] = {}
    subset_indices: dict[float, list[int]] = {}
    pool_indices = np.arange(len(train_pool))

    for frac in scarcity_levels:
        if frac >= 1.0:
            subsets[frac] = train_pool.copy()
            subset_indices[frac] = [int(plan.dev_indices[i]) for i in pool_indices]
        else:
            strat = None
            if target_col is not None and target_col in train_pool.columns:
                vc = train_pool[target_col].value_counts()
                n_sub = max(1, int(round(len(train_pool) * frac)))
                if len(vc) >= 2 and int(vc.min()) >= 2 and n_sub >= len(vc):
                    strat = train_pool[target_col]
            sub_idx, _ = train_test_split(
                pool_indices,
                train_size=frac,
                stratify=strat,
                random_state=random_seed,
            )
            subsets[frac] = train_pool.iloc[sub_idx].reset_index(drop=True)
            subset_indices[frac] = [int(plan.dev_indices[i]) for i in sub_idx]

    return ScarcitySplit(
        train_pool=train_pool,
        test_df=test_df,
        subsets=subsets,
        target_col=target_col,
        metadata={
            "dev_indices": plan.dev_indices,
            "test_indices": plan.test_indices,
            "subset_indices": subset_indices,
            "seed": random_seed,
            "test_size": test_size,
            "stratified": plan.stratified,
        },
    )


def get_feature_types(df: pd.DataFrame, target_col: str | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) excluding the target column if present."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def impute_and_clip_for_generation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit missing-value imputation on train_df only.

    Returns cleaned copies of (train_df, test_df) suitable for SDV synthesizers
    and fidelity/privacy evaluation without train-test leakage.
    """
    train_clean = train_df.copy()
    test_clean = test_df.copy()
    numeric_cols, categorical_cols = get_feature_types(train_clean, target_col)

    for col in numeric_cols:
        med = train_clean[col].median()
        median_val = float(med) if pd.notnull(med) else 0.0
        train_clean[col] = pd.to_numeric(train_clean[col], errors="coerce").fillna(median_val)
        test_clean[col] = pd.to_numeric(test_clean[col], errors="coerce").fillna(median_val)

    for col in categorical_cols:
        mode_series = train_clean[col].mode(dropna=True)
        mode_val = str(mode_series.iloc[0]) if not mode_series.empty else "missing"
        train_clean[col] = train_clean[col].fillna(mode_val).astype(str).str.strip()
        test_clean[col] = test_clean[col].fillna(mode_val).astype(str).str.strip()

    if target_col is not None and target_col in train_clean.columns:
        if pd.api.types.is_numeric_dtype(train_clean[target_col]):
            train_clean[target_col] = train_clean[target_col].astype(int)
            test_clean[target_col] = test_clean[target_col].astype(int)
        else:
            train_clean[target_col] = train_clean[target_col].astype(str).str.strip()
            test_clean[target_col] = test_clean[target_col].astype(str).str.strip()

    return train_clean, test_clean


def build_feature_preprocessor(
    train_df: pd.DataFrame,
    target_col: str | None = None,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for downstream ML classification or DCR."""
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
