"""Synthetic tabular data generators: SDV (GaussianCopula, CTGAN, TVAE) + SMOTE baseline."""

from dataclasses import dataclass, field
import time
from typing import Any
import uuid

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


@dataclass
class GeneratorResult:
    """Structured output from a generator adapter run with full provenance."""

    candidate_id: str
    synthetic_df: pd.DataFrame
    generator_name: str
    model_family: str
    configuration: dict[str, Any]
    random_seed: int
    training_dataset_ref: str
    feature_schema: dict[str, str]
    duration_seconds: float
    record_count: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    reproducibility: dict[str, Any] = field(default_factory=dict)


def _build_metadata(df: pd.DataFrame, target_col: str | None = None) -> Metadata:
    """Create SDV Metadata with explicit sdtypes so numeric features aren't misclassified as IDs."""
    metadata = Metadata.detect_from_dataframes(data={_TABLE_NAME: df})
    numeric_cols, categorical_cols = get_feature_types(df, target_col)
    for col in numeric_cols:
        metadata.update_column(column_name=col, sdtype="numerical", table_name=_TABLE_NAME)
    for col in categorical_cols:
        metadata.update_column(column_name=col, sdtype="categorical", table_name=_TABLE_NAME)
    if target_col is not None and target_col in df.columns:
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
    target_col: str | None,
    num_samples: int,
    minority_only: bool,
    random_seed: int,
    warnings_out: list[str] | None = None,
) -> pd.DataFrame:
    """Classic k-NN SMOTE interpolation supporting mixed numeric + categorical tables."""
    if target_col is None or target_col not in train_df.columns:
        raise ValueError("SMOTE is a supervised oversampling baseline and requires a target column.")

    rng = np.random.default_rng(random_seed)
    numeric_cols, categorical_cols = get_feature_types(train_df, target_col)
    feature_cols = numeric_cols + categorical_cols

    work = train_df[feature_cols].copy()
    encoder = None
    if categorical_cols:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        work[categorical_cols] = encoder.fit_transform(work[categorical_cols].astype(str))

    X_all = work.to_numpy(dtype=float)
    y_all = train_df[target_col].to_numpy(dtype=int)

    stds = np.std(X_all, axis=0)
    stds[stds == 0] = 1.0
    X_scaled = (X_all - np.mean(X_all, axis=0)) / stds

    if minority_only:
        classes_to_sample = [1]
    else:
        classes_to_sample = sorted(np.unique(y_all).tolist())
    class_counts = train_df[target_col].value_counts(normalize=True).to_dict()

    # Allocate exact counts across classes summing to num_samples
    per_class_counts: dict[int, int] = {}
    if minority_only:
        per_class_counts[1] = num_samples
    else:
        raw_alloc = [num_samples * class_counts.get(cls, 1.0 / len(classes_to_sample)) for cls in classes_to_sample]
        floors = [int(np.floor(x)) for x in raw_alloc]
        rem = num_samples - sum(floors)
        order = np.argsort([-(r - f) for r, f in zip(raw_alloc, floors)])
        for idx in order[:rem]:
            floors[idx] += 1
        for cls, cnt in zip(classes_to_sample, floors):
            if cnt > 0:
                per_class_counts[cls] = cnt

    synth_rows: list[np.ndarray] = []
    synth_targets: list[int] = []

    for cls, n_for_cls in per_class_counts.items():
        cls_idx = np.where(y_all == cls)[0]
        if len(cls_idx) == 0:
            continue
        X_cls = X_all[cls_idx]
        X_cls_scaled = X_scaled[cls_idx]

        k = min(5, len(cls_idx))
        if k <= 1:
            if warnings_out is not None:
                warnings_out.append(
                    f"SMOTE class {cls} has only {len(cls_idx)} sample(s); exact row copy occurred."
                )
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
            for c_idx in range(len(numeric_cols), len(feature_cols)):
                new_row[c_idx] = X_cls[i, c_idx] if lam < 0.5 else X_cls[j, c_idx]
            synth_rows.append(new_row)
            synth_targets.append(int(cls))

    if not synth_rows:
        return train_df.iloc[0:0].copy()

    synth_arr = np.vstack(synth_rows)[:num_samples]
    synth_df = pd.DataFrame(synth_arr, columns=feature_cols)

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
    target_col: str | None,
    generator_name: str,
    num_samples: int,
    epochs: int = 100,
    batch_size: int = 200,
    random_seed: int = 42,
    minority_only: bool = False,
) -> pd.DataFrame:
    """Fit a synthetic data generator on train_df only and sample exactly num_samples rows."""
    if num_samples <= 0:
        return train_df.iloc[0:0].copy()

    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    if generator_name == "smote":
        out = _generate_smote_samples(
            train_df=train_df,
            target_col=target_col,
            num_samples=num_samples,
            minority_only=minority_only,
            random_seed=random_seed,
        )
        assert len(out) == num_samples, f"Expected {num_samples} rows from smote, got {len(out)}."
        return out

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

    if minority_only and target_col is not None:
        try:
            cond = Condition(num_rows=num_samples, column_values={target_col: 1})
            sampled = synthesizer.sample_from_conditions(conditions=[cond])
            synthetic_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
        except Exception:
            sampled = synthesizer.sample(num_rows=max(num_samples * 5, 300))
            raw_df = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
            filtered = raw_df[raw_df[target_col].astype(int) == 1]
            synthetic_df = filtered.head(num_samples).copy()
            if len(synthetic_df) < num_samples:
                # Try one more larger unconditional sample rather than duplicating
                sampled2 = synthesizer.sample(num_rows=max(num_samples * 10, 600))
                raw_df2 = sampled2[_TABLE_NAME] if isinstance(sampled2, dict) else sampled2
                filtered2 = raw_df2[raw_df2[target_col].astype(int) == 1]
                synthetic_df = filtered2.head(num_samples).copy()
                if len(synthetic_df) < num_samples:
                    synthetic_df = raw_df.head(num_samples).copy()
    else:
        synthetic_df = pd.DataFrame()
        for attempt in range(2):
            batch_req = num_samples if attempt == 0 else num_samples - len(synthetic_df)
            sampled = synthesizer.sample(num_rows=batch_req)
            part = sampled[_TABLE_NAME] if isinstance(sampled, dict) else sampled
            synthetic_df = pd.concat([synthetic_df, part], ignore_index=True)
            if len(synthetic_df) >= num_samples:
                synthetic_df = synthetic_df.head(num_samples).copy()
                break

    if len(synthetic_df) != num_samples:
        raise RuntimeError(
            f"Generator '{generator_name}' produced {len(synthetic_df)} rows instead of requested {num_samples}."
        )

    if target_col is not None and target_col in synthetic_df.columns and pd.api.types.is_numeric_dtype(train_df[target_col]):
        synthetic_df[target_col] = pd.to_numeric(synthetic_df[target_col], errors="coerce").fillna(0).astype(int)

    return synthetic_df[train_df.columns].reset_index(drop=True)


def run_generator_adapter(
    train_df: pd.DataFrame,
    target_col: str | None,
    generator_name: str,
    num_samples: int,
    epochs: int = 100,
    batch_size: int = 200,
    random_seed: int = 42,
    minority_only: bool = False,
    training_dataset_ref: str = "train_split",
    candidate_id: str | None = None,
    generate_fn: Any = None,
) -> GeneratorResult:
    """Execute a generator with standardized provenance, schema, duration, and row-count checks."""
    cid = candidate_id or f"cand-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    warnings: list[str] = []
    errors: list[str] = []
    model_family = (
        "conventional_oversampling_baseline"
        if generator_name == "smote"
        else ("statistical_copula_baseline" if generator_name == "gaussian_copula" else "deep_generative_model")
    )
    feature_schema = {col: str(train_df[col].dtype) for col in train_df.columns}
    cfg = {
        "epochs": epochs if generator_name in ("ctgan", "tvae") else None,
        "batch_size": _effective_batch_size(len(train_df), batch_size) if generator_name in ("ctgan", "tvae") else None,
        "minority_only": minority_only,
        "requested_samples": num_samples,
    }

    try:
        if generate_fn is not None:
            synth_df = generate_fn(
                train_df,
                target_col=target_col,
                generator_name=generator_name,
                num_samples=num_samples,
                epochs=epochs,
                batch_size=batch_size,
                random_seed=random_seed,
                minority_only=minority_only,
            )
        elif generator_name == "smote":
            np.random.seed(random_seed)
            synth_df = _generate_smote_samples(
                train_df=train_df,
                target_col=target_col,
                num_samples=num_samples,
                minority_only=minority_only,
                random_seed=random_seed,
                warnings_out=warnings,
            )
            assert len(synth_df) == num_samples
        else:
            synth_df = generate_synthetic_data(
                train_df=train_df,
                target_col=target_col,
                generator_name=generator_name,
                num_samples=num_samples,
                epochs=epochs,
                batch_size=batch_size,
                random_seed=random_seed,
                minority_only=minority_only,
            )
    except Exception as exc:
        errors.append(str(exc))
        synth_df = train_df.iloc[0:0].copy()

    duration = round(time.perf_counter() - t0, 3)
    return GeneratorResult(
        candidate_id=cid,
        synthetic_df=synth_df,
        generator_name=generator_name,
        model_family=model_family,
        configuration=cfg,
        random_seed=random_seed,
        training_dataset_ref=training_dataset_ref,
        feature_schema=feature_schema,
        duration_seconds=duration,
        record_count=int(len(synth_df)),
        warnings=warnings,
        errors=errors,
        reproducibility={
            "generator_seed": random_seed,
            "train_rows": int(len(train_df)),
            "requested_rows": int(num_samples),
        },
    )
