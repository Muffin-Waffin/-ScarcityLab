"""Synthetic tabular data generators: SDV (GaussianCopula, CTGAN, TVAE) + SMOTE."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder
import torch
from sdv.metadata import Metadata
from sdv.sampling import Condition
from sdv.single_table import (
    CTGANSynthesizer,
    GaussianCopulaSynthesizer,
    TVAESynthesizer,
)

from src.preprocessing import get_feature_types


_TABLE_NAME = "data"


def _build_metadata(df: pd.DataFrame, target_col: str) -> Metadata:
    """Create SDV Metadata with explicit sdtypes so numeric features aren't misclassified as IDs."""
    metadata = Metadata.detect_from_dataframes(data={_TABLE_NAME: df})
    numeric_cols, categorical_cols = get_feature_types(df, target_col)
    for col in numeric_cols:
        metadata.update_column(column_name=col, sdtype="numerical", table_name=_TABLE_NAME)
    for col in categorical_cols:
        metadata.update_column(column_name=col, sdtype="categorical", table_name=_TABLE_NAME)
    metadata.update_column(
        column_name=target_col,
        sdtype="categorical",
        table_name=_TABLE_NAME,
    )
    return metadata


def _effective_batch_size(n_rows: int, requested_batch_size: int) -> int:
    """Return a batch size <= n_rows that is divisible by CTGAN's pac=10."""
    capped = min(requested_batch_size, max(10, n_rows))
    aligned = (capped // 10) * 10
    return max(10, aligned)


def _generate_smote_samples(
    train_df: pd.DataFrame,
    target_col: str,
    num_samples: int,
    minority_only: bool,
    random_seed: int,
) -> pd.DataFrame:
    """Classic k-NN SMOTE interpolation supporting mixed numeric + categorical tables."""
    rng = np.random.default_rng(random_seed)
    numeric_cols, categorical_cols = get_feature_types(train_df, target_col)
    feature_cols = numeric_cols + categorical_cols

    # Encode categoricals ordinally so nearest neighbors work on mixed types
    work = train_df[feature_cols].copy()
    encoder = None
    if categorical_cols:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        work[categorical_cols] = encoder.fit_transform(work[categorical_cols].astype(str))

    X_all = work.to_numpy(dtype=float)
    y_all = train_df[target_col].to_numpy(dtype=int)

    # Standardize numeric columns for neighbor distance computation
    stds = np.std(X_all, axis=0)
    stds[stds == 0] = 1.0
    X_scaled = (X_all - np.mean(X_all, axis=0)) / stds

    classes_to_sample = [1] if minority_only else sorted(np.unique(y_all).tolist())
    # Preserve original class proportions unless minority_only=True
    class_counts = train_df[target_col].value_counts(normalize=True).to_dict()

    synth_rows: list[np.ndarray] = []
    synth_targets: list[int] = []

    for cls in classes_to_sample:
        cls_idx = np.where(y_all == cls)[0]
        if len(cls_idx) == 0:
            continue
        n_for_cls = num_samples if minority_only else max(1, int(round(num_samples * class_counts.get(cls, 0.5))))
        X_cls = X_all[cls_idx]
        X_cls_scaled = X_scaled[cls_idx]

        k = min(5, len(cls_idx))
        if k <= 1:
            chosen = rng.integers(0, len(cls_idx), size=n_for_cls)
            for idx in chosen:
                synth_rows.append(X_cls[idx].copy())
                synth_targets.append(int(cls))
            continue

        nn = NearestNeighbors(n_neighbors=k).fit(X_cls_scaled)
        _, neighbors = nn.kneighbors(X_cls_scaled)

        for _ in range(n_for_cls):
            i = int(rng.integers(0, len(cls_idx)))
            nbr_choices = neighbors[i, 1:] if neighbors.shape[1] > 1 else neighbors[i]
            j = int(rng.choice(nbr_choices))
            lam = float(rng.random())
            new_row = X_cls[i] + lam * (X_cls[j] - X_cls[i])
            # For categorical columns, pick discrete category from i or j
            for c_idx in range(len(numeric_cols), len(feature_cols)):
                new_row[c_idx] = X_cls[i, c_idx] if lam < 0.5 else X_cls[j, c_idx]
            synth_rows.append(new_row)
            synth_targets.append(int(cls))

    if not synth_rows:
        return train_df.iloc[0:0].copy()

    synth_arr = np.vstack(synth_rows)[:num_samples]
    synth_df = pd.DataFrame(synth_arr, columns=feature_cols)

    # Restore integer dtypes for numeric columns that were integers in train_df
    for col in numeric_cols:
        if pd.api.types.is_integer_dtype(train_df[col]):
            synth_df[col] = np.rint(synth_df[col]).astype(int)
        else:
            synth_df[col] = synth_df[col].astype(float)

    if encoder is not None and categorical_cols:
        cat_idx = np.clip(
            np.rint(synth_df[categorical_cols].to_numpy(dtype=float)).astype(int),
            0,
            None,
        )
        decoded = encoder.inverse_transform(cat_idx)
        for idx, col in enumerate(categorical_cols):
            synth_df[col] = decoded[:, idx]

    synth_df[target_col] = synth_targets[: len(synth_df)]
    return synth_df[train_df.columns]


def generate_synthetic_data(
    train_df: pd.DataFrame,
    target_col: str,
    generator_name: str,
    num_samples: int,
    epochs: int = 100,
    batch_size: int = 200,
    random_seed: int = 42,
    minority_only: bool = False,
) -> pd.DataFrame:
    """Fit a synthetic data generator on train_df only and sample num_samples rows."""
    if num_samples <= 0:
        return train_df.iloc[0:0].copy()

    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    if generator_name == "smote":
        return _generate_smote_samples(
            train_df=train_df,
            target_col=target_col,
            num_samples=num_samples,
            minority_only=minority_only,
            random_seed=random_seed,
        )

    metadata = _build_metadata(train_df, target_col)
    eff_batch = _effective_batch_size(len(train_df), batch_size)

    if generator_name == "gaussian_copula":
        synthesizer = GaussianCopulaSynthesizer(metadata)
    elif generator_name == "ctgan":
        synthesizer = CTGANSynthesizer(
            metadata,
            epochs=epochs,
            batch_size=eff_batch,
            verbose=False,
        )
    elif generator_name == "tvae":
        synthesizer = TVAESynthesizer(
            metadata,
            epochs=epochs,
            batch_size=eff_batch,
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown generator: {generator_name}")

    synthesizer.fit({_TABLE_NAME: train_df})

    if minority_only:
        try:
            cond = Condition(num_rows=num_samples, column_values={target_col: 1})
            sampled = synthesizer.sample_from_conditions(conditions=[cond])
            synthetic_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
        except Exception:
            # Fallback: oversample and filter minority class
            sampled = synthesizer.sample(num_rows=max(num_samples * 4, 200))
            raw_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
            filtered = raw_df[raw_df[target_col].astype(int) == 1]
            synthetic_df = filtered.head(num_samples).copy()
            if synthetic_df.empty:
                synthetic_df = raw_df.head(num_samples).copy()
    else:
        sampled = synthesizer.sample(num_rows=num_samples)
        synthetic_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled

    synthetic_df[target_col] = synthetic_df[target_col].astype(int)
    return synthetic_df
