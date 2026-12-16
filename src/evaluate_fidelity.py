"""Statistical fidelity evaluation between real and synthetic tabular data."""

from typing import Any
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from src.preprocessing import get_feature_types


def evaluate_statistical_fidelity(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str | None = None,
    include_feature_details: bool = False,
) -> dict[str, Any]:
    """Compute marginal distribution, summary stat, and correlation fidelity metrics."""
    if synth_df.empty:
        return {}

    numeric_cols, categorical_cols = get_feature_types(real_df, target_col)

    ks_stats: list[float] = []
    wasserstein_dists: list[float] = []
    mean_abs_diffs: list[float] = []
    std_abs_diffs: list[float] = []
    missing_rate_diffs: list[float] = []
    feature_summary: list[dict[str, Any]] = []

    for col in numeric_cols:
        r_missing = float(real_df[col].isna().mean())
        s_missing = float(synth_df[col].isna().mean()) if col in synth_df.columns else 1.0
        missing_rate_diffs.append(abs(r_missing - s_missing))

        r_vals = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        s_vals = pd.to_numeric(synth_df[col], errors="coerce").dropna().to_numpy(dtype=float) if col in synth_df.columns else np.array([])
        if len(r_vals) == 0 or len(s_vals) == 0:
            continue

        ks_res = ks_2samp(r_vals, s_vals)
        ks_val = float(ks_res.statistic)
        ks_stats.append(ks_val)

        scale = float(np.std(r_vals)) or 1.0
        w_dist = float(wasserstein_distance(r_vals, s_vals) / scale)
        wasserstein_dists.append(w_dist)

        m_diff = float(abs(np.mean(r_vals) - np.mean(s_vals)) / scale)
        s_diff = float(abs(np.std(r_vals) - np.std(s_vals)) / scale)
        mean_abs_diffs.append(m_diff)
        std_abs_diffs.append(s_diff)

        if include_feature_details:
            feature_summary.append({
                "column": col,
                "type": "numeric",
                "ks_stat": round(ks_val, 4),
                "norm_wasserstein": round(w_dist, 4),
                "real_mean": round(float(np.mean(r_vals)), 4),
                "synth_mean": round(float(np.mean(s_vals)), 4),
                "real_std": round(float(np.std(r_vals)), 4),
                "synth_std": round(float(np.std(s_vals)), 4),
            })

    tvd_scores: list[float] = []
    js_scores: list[float] = []
    cat_cols_to_eval = list(categorical_cols)
    if target_col is not None and target_col in real_df.columns and target_col in synth_df.columns:
        cat_cols_to_eval.append(target_col)

    for col in cat_cols_to_eval:
        r_missing = float(real_df[col].isna().mean())
        s_missing = float(synth_df[col].isna().mean()) if col in synth_df.columns else 1.0
        missing_rate_diffs.append(abs(r_missing - s_missing))

        r_counts = real_df[col].astype(str).value_counts(normalize=True)
        s_counts = synth_df[col].astype(str).value_counts(normalize=True)
        all_cats = sorted(set(r_counts.index).union(set(s_counts.index)))
        p = np.array([r_counts.get(c, 0.0) for c in all_cats], dtype=float)
        q = np.array([s_counts.get(c, 0.0) for c in all_cats], dtype=float)

        tvd = 0.5 * float(np.sum(np.abs(p - q)))
        js = float(jensenshannon(p, q, base=2.0))
        tvd_scores.append(tvd)
        if not np.isnan(js):
            js_scores.append(js)

        if include_feature_details:
            feature_summary.append({
                "column": col,
                "type": "categorical",
                "tvd": round(tvd, 4),
                "js_dist": round(js, 4) if not np.isnan(js) else None,
                "real_categories": int(len(r_counts)),
                "synth_categories": int(len(s_counts)),
            })

    corr_diff_mae = float("nan")
    corr_diff_frobenius = float("nan")
    if len(numeric_cols) >= 2:
        r_corr = real_df[numeric_cols].corr().fillna(0.0).to_numpy()
        s_corr = synth_df[numeric_cols].corr().fillna(0.0).to_numpy()
        diff = r_corr - s_corr
        corr_diff_mae = float(np.mean(np.abs(diff)))
        corr_diff_frobenius = float(np.linalg.norm(diff, ord="fro"))

    out: dict[str, Any] = {
        "mean_ks_stat": float(np.mean(ks_stats)) if ks_stats else float("nan"),
        "mean_norm_wasserstein": float(np.mean(wasserstein_dists)) if wasserstein_dists else float("nan"),
        "mean_norm_mean_diff": float(np.mean(mean_abs_diffs)) if mean_abs_diffs else float("nan"),
        "mean_norm_std_diff": float(np.mean(std_abs_diffs)) if std_abs_diffs else float("nan"),
        "mean_cat_tvd": float(np.mean(tvd_scores)) if tvd_scores else float("nan"),
        "mean_cat_js_dist": float(np.mean(js_scores)) if js_scores else float("nan"),
        "mean_missing_rate_diff": float(np.mean(missing_rate_diffs)) if missing_rate_diffs else 0.0,
        "corr_matrix_mae": corr_diff_mae,
        "corr_matrix_frobenius": corr_diff_frobenius,
    }
    if target_col is not None and target_col in real_df.columns and target_col in synth_df.columns:
        out["synth_minority_rate"] = float((synth_df[target_col] == 1).mean())
        out["real_minority_rate"] = float((real_df[target_col] == 1).mean())
    if include_feature_details:
        out["feature_level_summary"] = feature_summary
    return out
