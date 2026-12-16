"""Dataset validation, schema inference, statistical profiling, and quality checks."""

import re
from typing import Any
import numpy as np
import pandas as pd

from src.pii_scanner import scan_dataframe_for_pii

_BP_REGEX = re.compile(r"^\d{2,3}\s*/\s*\d{2,3}$")


def infer_column_type(series: pd.Series) -> str:
    """Infer semantic column type: boolean, numeric, categorical, datetime, or unknown."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return "unknown"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        uniq = set(non_null.unique().tolist())
        if uniq.issubset({0, 1}) and len(uniq) <= 2:
            return "numeric"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def profile_dataframe(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    """Compute schema, overview stats, distributions, data-quality flags, and PII scan."""
    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    total_cells = max(1, n_rows * n_cols)
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    pii_scan = scan_dataframe_for_pii(df, target_col=target_col)
    pii_map = {item["column"]: item for item in pii_scan["flagged_columns"]}

    schema: list[dict[str, Any]] = []
    numeric_dists: list[dict[str, Any]] = []
    categorical_dists: list[dict[str, Any]] = []
    constant_cols: list[str] = []
    near_constant_cols: list[str] = []
    high_card_cols: list[str] = []
    likely_id_cols: list[str] = []
    outlier_flags: list[dict[str, Any]] = []
    rare_category_flags: list[dict[str, Any]] = []
    numeric_cols_list: list[str] = []
    numeric_feature_cols: list[str] = []
    categorical_feature_cols: list[str] = []
    target_cols_list: list[str] = []
    composite_cols: list[dict[str, str]] = []

    type_counts = {"numeric": 0, "categorical": 0, "boolean": 0, "datetime": 0, "unknown": 0}
    feature_type_counts = {"numeric": 0, "categorical": 0, "boolean": 0, "datetime": 0, "unknown": 0}

    for col in df.columns:
        s = df[col]
        inferred_type = infer_column_type(s)
        type_counts[inferred_type] = type_counts.get(inferred_type, 0) + 1
        missing_count = int(s.isna().sum())
        missing_pct = round(missing_count / max(1, n_rows) * 100.0, 2)
        unique_count = int(s.nunique(dropna=True))

        pii_info = pii_map.get(col)
        role = "feature"
        if col == target_col:
            role = "target"
            target_cols_list.append(col)
        elif pii_info and pii_info["pii_type"] in ("identifier", "high_cardinality_id"):
            role = "identifier"
            if col not in likely_id_cols:
                likely_id_cols.append(col)
        else:
            feature_type_counts[inferred_type] = feature_type_counts.get(inferred_type, 0) + 1
            if inferred_type == "numeric":
                numeric_feature_cols.append(col)
            elif inferred_type in ("categorical", "boolean"):
                categorical_feature_cols.append(col)

        # Detect composite string columns like Blood Pressure "126/83"
        if inferred_type == "categorical":
            sample_vals = s.dropna().astype(str).str.strip().head(50)
            if len(sample_vals) > 0 and float(sample_vals.apply(lambda v: bool(_BP_REGEX.match(v))).mean()) >= 0.7:
                composite_cols.append({
                    "column": col,
                    "pattern": "systolic/diastolic",
                    "recommendation": f"Split '{col}' into numeric systolic and diastolic columns before modelling.",
                })

        # Sample up to 3 values safely (mask if PII flagged)
        raw_examples = s.dropna().astype(str).head(3).tolist()
        examples = ["[REDACTED_PII]" for _ in raw_examples] if pii_info else raw_examples

        schema.append(
            {
                "name": col,
                "inferred_type": inferred_type,
                "confirmed_type": inferred_type,
                "role": role,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "examples": examples,
                "pii_signal": pii_info,
            }
        )

        if unique_count <= 1:
            constant_cols.append(col)
        elif n_rows >= 20:
            top_freq = float(s.value_counts(normalize=True, dropna=True).iloc[0])
            if top_freq >= 0.95:
                near_constant_cols.append(col)

        if inferred_type == "categorical" and n_rows >= 20:
            if unique_count / n_rows >= 0.9:
                if col not in likely_id_cols:
                    likely_id_cols.append(col)
            if unique_count > 30:
                high_card_cols.append(col)

        # Distributions
        if inferred_type == "numeric":
            numeric_cols_list.append(col)
            vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    outliers = int(np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)))
                    if outliers > 0:
                        outlier_flags.append(
                            {
                                "column": col,
                                "outlier_count": outliers,
                                "outlier_pct": round(outliers / len(vals) * 100.0, 2),
                            }
                        )
                counts, edges = np.histogram(vals, bins=min(10, max(3, unique_count)))
                numeric_dists.append(
                    {
                        "column": col,
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "min": round(float(np.min(vals)), 4),
                        "median": round(float(np.median(vals)), 4),
                        "max": round(float(np.max(vals)), 4),
                        "bins": [f"{edges[i]:.2f}–{edges[i+1]:.2f}" for i in range(len(edges) - 1)],
                        "counts": [int(c) for c in counts],
                    }
                )
        elif inferred_type in ("categorical", "boolean"):
            vc = s.fillna("<MISSING>").astype(str).value_counts()
            top_vc = vc.head(10)
            categorical_dists.append(
                {
                    "column": col,
                    "categories": [str(k) for k in top_vc.index],
                    "counts": [int(v) for v in top_vc.values],
                    "truncated": len(vc) > 10,
                }
            )
            rare = vc[vc <= max(2, int(0.01 * n_rows))]
            if len(rare) > 0:
                rare_category_flags.append(
                    {"column": col, "rare_level_count": int(len(rare))}
                )

    # Numeric correlation matrix (top 12 numeric columns for clean UI rendering)
    corr_cols = numeric_cols_list[:12]
    correlation = {"columns": corr_cols, "matrix": []}
    if len(corr_cols) >= 2:
        cmat = df[corr_cols].corr().fillna(0.0).round(3).to_numpy().tolist()
        correlation["matrix"] = cmat

    binary_candidates = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
    target_dist = None
    if target_col and target_col in df.columns:
        vc = df[target_col].dropna().astype(str).value_counts()
        if len(vc) > 0:
            maj = int(vc.max())
            min_c = int(vc.min())
            target_dist = {
                "column": target_col,
                "counts": {str(k): int(v) for k, v in vc.items()},
                "imbalance_ratio": round(maj / max(1, min_c), 2),
            }

    profile = {
        "overview": {
            "row_count": n_rows,
            "column_count": n_cols,
            "feature_count": len(numeric_feature_cols) + len(categorical_feature_cols),
            "type_counts": type_counts,
            "feature_type_counts": feature_type_counts,
            "target_columns": target_cols_list,
            "identifier_columns": likely_id_cols,
            "numeric_feature_columns": numeric_feature_cols,
            "categorical_feature_columns": categorical_feature_cols,
            "composite_columns": composite_cols,
            "missing_cells": missing_cells,
            "missing_pct": round(missing_cells / total_cells * 100.0, 2),
            "duplicate_rows": dup_rows,
            "duplicate_pct": round(dup_rows / max(1, n_rows) * 100.0, 2),
            "binary_candidates": binary_candidates,
            "target_distribution": target_dist,
            "constant_columns": constant_cols,
            "near_constant_columns": near_constant_cols,
            "high_cardinality_columns": high_card_cols,
            "likely_identifier_columns": likely_id_cols,
        },
        "distributions": {
            "numeric": numeric_dists,
            "categorical": categorical_dists,
            "correlation": correlation,
        },
        "quality": {
            "missing_pct": round(missing_cells / total_cells * 100.0, 2),
            "duplicate_rows": dup_rows,
            "constant_columns": constant_cols,
            "outlier_flags": outlier_flags,
            "rare_category_flags": rare_category_flags,
        },
    }
    return {"schema": schema, "profile": profile, "pii_scan": pii_scan}
