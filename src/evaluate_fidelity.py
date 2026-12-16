"""Statistical fidelity evaluation between real and synthetic tabular data (Section 5.5)."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from src.preprocessing import get_feature_types


def evaluate_statistical_fidelity(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str,
) -> dict[str, float]:
    """Compute marginal distribution, summary stat, and correlation fidelity metrics."""
    if synth_df.empty:
        return {}

    numeric_cols, categorical_cols = get_feature_types(real_df, target_col)

    ks_stats: list[float] = []
    wasserstein_dists: list[float] = []
    mean_abs_diffs: list[float] = []
    std_abs_diffs: list[float] = []

    for col in numeric_cols:
        r_vals = real_df[col].dropna().to_numpy(dtype=float)
        s_vals = synth_df[col].dropna().to_numpy(dtype=float)
        if len(r_vals) == 0 or len(s_vals) == 0:
            continue

        ks_res = ks_2samp(r_vals, s_vals)
        ks_stats.append(float(ks_res.statistic))

        # Normalize by real std so Wasserstein distance is comparable across feature scales
        scale = float(np.std(r_vals)) or 1.0
        w_dist = wasserstein_distance(r_vals, s_vals) / scale
        wasserstein_dists.append(float(w_dist))

        mean_abs_diffs.append(float(abs(np.mean(r_vals) - np.mean(s_vals)) / scale))
        std_abs_diffs.append(float(abs(np.std(r_vals) - np.std(s_vals)) / scale))

    tvd_scores: list[float] = []
    js_scores: list[float] = []
    for col in categorical_cols + [target_col]:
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

    # Correlation matrix similarity on numeric features
    corr_diff_mae = float("nan")
    corr_diff_frobenius = float("nan")
    if len(numeric_cols) >= 2:
        r_corr = real_df[numeric_cols].corr().fillna(0.0).to_numpy()
        s_corr = synth_df[numeric_cols].corr().fillna(0.0).to_numpy()
        diff = r_corr - s_corr
        corr_diff_mae = float(np.mean(np.abs(diff)))
        corr_diff_frobenius = float(np.linalg.norm(diff, ord="fro"))

    return {
        "mean_ks_stat": float(np.mean(ks_stats)) if ks_stats else float("nan"),
        "mean_norm_wasserstein": (
            float(np.mean(wasserstein_dists)) if wasserstein_dists else float("nan")
        ),
        "mean_norm_mean_diff": (
            float(np.mean(mean_abs_diffs)) if mean_abs_diffs else float("nan")
        ),
        "mean_norm_std_diff": (
            float(np.mean(std_abs_diffs)) if std_abs_diffs else float("nan")
        ),
        "mean_cat_tvd": float(np.mean(tvd_scores)) if tvd_scores else float("nan"),
        "mean_cat_js_dist": float(np.mean(js_scores)) if js_scores else float("nan"),
        "corr_matrix_mae": corr_diff_mae,
        "corr_matrix_frobenius": corr_diff_frobenius,
        "synth_minority_rate": float((synth_df[target_col] == 1).mean()),
        "real_minority_rate": float((real_df[target_col] == 1).mean()),
    }
