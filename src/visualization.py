"""Visualization helpers for comparative analysis across scarcity, methods, and ratios."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_utility_vs_scarcity(utility_df: pd.DataFrame, out_path: Path) -> None:
    """Plot F1 and ROC-AUC across scarcity levels for real-only vs 1.0x synthetic."""
    df_1x = utility_df[
        (utility_df["generator"] == "real_only") | (utility_df["synthetic_ratio"] == 1.0)
    ].copy()
    if df_1x.empty:
        return

    df_1x["scarcity_pct"] = (df_1x["scarcity_level"] * 100).astype(int)
    classifiers = sorted(df_1x["classifier"].unique())

    fig, axes = plt.subplots(2, len(classifiers), figsize=(5.5 * len(classifiers), 8), sharex=True)
    if len(classifiers) == 1:
        axes = axes.reshape(2, 1)

    for col_idx, clf_name in enumerate(classifiers):
        sub = df_1x[df_1x["classifier"] == clf_name]
        sns.lineplot(
            data=sub, x="scarcity_pct", y="f1", hue="generator", marker="o", ax=axes[0, col_idx]
        )
        axes[0, col_idx].set_title(f"{clf_name.replace('_', ' ').title()} — F1 Score")
        axes[0, col_idx].set_ylabel("F1 Score")

        sns.lineplot(
            data=sub, x="scarcity_pct", y="pr_auc", hue="generator", marker="o", ax=axes[1, col_idx]
        )
        axes[1, col_idx].set_title(f"{clf_name.replace('_', ' ').title()} — PR-AUC")
        axes[1, col_idx].set_xlabel("Real Training Data Scarcity (%)")
        axes[1, col_idx].set_ylabel("PR-AUC")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ratio_effect(utility_df: pd.DataFrame, out_path: Path) -> None:
    """Plot F1 delta over real-only baseline across synthetic-to-real ratios."""
    aug = utility_df[utility_df["generator"] != "real_only"].copy()
    if aug.empty or "f1_delta" not in aug.columns:
        return

    aug["scarcity_pct"] = (aug["scarcity_level"] * 100).astype(int).astype(str) + "%"
    g = sns.relplot(
        data=aug,
        x="synthetic_ratio",
        y="f1_delta",
        hue="generator",
        style="scarcity_pct",
        col="classifier",
        kind="line",
        marker="o",
        height=4.2,
        aspect=1.15,
    )
    for ax in g.axes.flat:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_xlabel("Synthetic-to-Real Ratio")
        ax.set_ylabel("F1 Delta vs Real-Only")
    g.figure.suptitle("Effect of Synthetic-to-Real Ratio on F1 Improvement", y=1.03)
    g.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(g.figure)


def plot_fidelity_vs_utility(
    utility_df: pd.DataFrame,
    fidelity_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Scatter plot comparing statistical fidelity (KS stat) against utility gain (F1 delta)."""
    aug = utility_df[utility_df["generator"] != "real_only"].copy()
    if aug.empty or fidelity_df.empty:
        return

    merged = aug.merge(
        fidelity_df,
        on=["scarcity_level", "generator", "synthetic_ratio"],
        how="inner",
    )
    if merged.empty:
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sns.scatterplot(
        data=merged,
        x="mean_ks_stat",
        y="f1_delta",
        hue="generator",
        style="classifier",
        s=90,
        ax=ax,
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title("Statistical Fidelity (Mean KS Stat, lower=closer) vs. Utility Gain (F1 Delta)")
    ax.set_xlabel("Mean KS Statistic (Lower = Higher Fidelity)")
    ax.set_ylabel("F1 Delta vs Real-Only Baseline")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_privacy_summary(privacy_df: pd.DataFrame, out_path: Path) -> None:
    """Plot DCR train-to-test ratio and exact match / invalid rates by generator."""
    if privacy_df.empty:
        return

    summary = (
        privacy_df.groupby("generator", as_index=False)[
            ["dcr_train_to_test_ratio", "invalid_record_rate", "exact_real_match_rate"]
        ]
        .mean()
        .melt(id_vars="generator", var_name="metric", value_name="value")
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=summary, x="metric", y="value", hue="generator", ax=ax)
    ax.set_title("Data Quality & Privacy Checks (Mean Across Conditions)")
    ax.set_xlabel("")
    ax.set_ylabel("Value / Rate")
    plt.xticks(rotation=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_shap_comparison(
    real_shap: pd.DataFrame,
    aug_shap: pd.DataFrame,
    aug_label: str,
    out_path: Path,
    top_k: int = 10,
) -> None:
    """Compare top-k SHAP feature importances between real-only and augmented models."""
    if real_shap.empty or aug_shap.empty:
        return

    top_feats = real_shap.head(top_k)["feature"].tolist()
    r_sub = real_shap[real_shap["feature"].isin(top_feats)].assign(condition="Real-Only")
    a_sub = aug_shap[aug_shap["feature"].isin(top_feats)].assign(condition=aug_label)
    combined = pd.concat([r_sub, a_sub], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.barplot(data=combined, y="feature", x="mean_abs_shap", hue="condition", ax=ax)
    ax.set_title(f"Top {top_k} SHAP Feature Importances: Real-Only vs. {aug_label}")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
