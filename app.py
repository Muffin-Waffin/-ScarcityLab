"""Interactive Streamlit dashboard for the Synthetic Data Scarcity Study."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import ExperimentConfig

sns.set_theme(style="whitegrid", context="notebook")

st.set_page_config(
    page_title="Synthetic Data Scarcity Study",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    """Load a CSV file if it exists and is non-empty; otherwise return None."""
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def format_scarcity_pct(series: pd.Series) -> pd.Series:
    """Convert fractional scarcity levels (e.g., 0.10) to integer percentages (10)."""
    return (series * 100).round().astype(int)


def render_missing_results_notice(cfg: ExperimentConfig) -> None:
    """Display clear instructions when experiment outputs have not been generated yet."""
    st.warning(
        "Experiment results were not found in `results/`. "
        "Run the experiment pipeline first to generate utility, fidelity, privacy, and figure outputs."
    )
    st.markdown("### How to Generate Results")
    st.code("python -m experiments.run_experiments", language="bash")
    st.caption(
        f"Expected directory: `{cfg.results_dir}` "
        "(containing `utility_results.csv`, `fidelity_results.csv`, `privacy_results.csv`, and `figures/`)."
    )


def main() -> None:
    """Render the Synthetic Data Generation for Data-Scarce Models dashboard."""
    cfg = ExperimentConfig()

    st.title("Synthetic Data Generation for Data-Scarce Models")
    st.markdown(
        "Interactive explorer for predictive utility, synthetic-to-real augmentation ratios, "
        "statistical fidelity, privacy/memorisation checks, and SHAP explainability."
    )

    utility_df = load_csv_if_exists(str(cfg.results_dir / "utility_results.csv"))
    fidelity_df = load_csv_if_exists(str(cfg.results_dir / "fidelity_results.csv"))
    privacy_df = load_csv_if_exists(str(cfg.results_dir / "privacy_results.csv"))

    if utility_df is None and fidelity_df is None and privacy_df is None:
        render_missing_results_notice(cfg)
        st.stop()

    # Sidebar global filters
    st.sidebar.header("Filters")
    available_classifiers = (
        sorted(utility_df["classifier"].dropna().unique().tolist())
        if utility_df is not None and "classifier" in utility_df.columns
        else list(cfg.classifiers)
    )
    selected_classifiers = st.sidebar.multiselect(
        "Classifiers",
        options=available_classifiers,
        default=available_classifiers,
    )

    available_generators = (
        sorted(
            g
            for g in utility_df["generator"].dropna().unique().tolist()
            if g != "real_only"
        )
        if utility_df is not None and "generator" in utility_df.columns
        else list(cfg.generators)
    )
    selected_generators = st.sidebar.multiselect(
        "Synthetic Generators",
        options=available_generators,
        default=available_generators,
    )

    if utility_df is not None and "scarcity_level" in utility_df.columns:
        all_scarcities = sorted(utility_df["scarcity_level"].dropna().unique().tolist())
    else:
        all_scarcities = list(cfg.scarcity_levels)

    selected_scarcities = st.sidebar.multiselect(
        "Scarcity Levels",
        options=all_scarcities,
        default=all_scarcities,
        format_func=lambda x: f"{int(round(x * 100))}%",
    )

    tabs = st.tabs(
        [
            "Overview & Scarcity Curves",
            "Ratio Analysis",
            "Fidelity vs. Utility",
            "Quality & Privacy",
            "Explainability & Figures",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Overview & Scarcity Curves
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Predictive Utility Across Real-Data Scarcity Levels")
        if utility_df is None or utility_df.empty:
            st.info("`results/utility_results.csv` is not available yet.")
        else:
            filt_u = utility_df[
                utility_df["classifier"].isin(selected_classifiers)
                & utility_df["scarcity_level"].isin(selected_scarcities)
                & (
                    (utility_df["generator"] == "real_only")
                    | (utility_df["generator"].isin(selected_generators))
                )
            ].copy()

            # Top KPI row
            aug_u = filt_u[filt_u["generator"] != "real_only"]
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Best F1", f"{filt_u['f1'].max():.4f}" if not filt_u.empty else "N/A")
            col2.metric(
                "Best PR-AUC",
                f"{filt_u['pr_auc'].max():.4f}" if not filt_u.empty else "N/A",
            )
            col3.metric(
                "Best ROC-AUC",
                f"{filt_u['roc_auc'].max():.4f}" if not filt_u.empty else "N/A",
            )
            if not aug_u.empty and "f1_delta" in aug_u.columns:
                col4.metric("Max F1 Delta vs Real-Only", f"{aug_u['f1_delta'].max():+.4f}")
            else:
                col4.metric("Max F1 Delta vs Real-Only", "N/A")

            c_left, c_right = st.columns(2)
            metric_options = [
                m for m in ("f1", "pr_auc", "roc_auc", "accuracy", "precision", "recall")
                if m in filt_u.columns
            ]
            selected_metric = c_left.selectbox(
                "Utility Metric",
                options=metric_options,
                index=0,
                format_func=lambda m: m.upper().replace("_", "-"),
            )

            ratios_available = sorted(
                r for r in filt_u["synthetic_ratio"].dropna().unique().tolist() if r > 0
            )
            default_ratio_idx = (
                ratios_available.index(1.0) if 1.0 in ratios_available else 0
            )
            selected_ratio_overview = (
                c_right.selectbox(
                    "Synthetic-to-Real Ratio (for curve comparison)",
                    options=ratios_available,
                    index=default_ratio_idx,
                    format_func=lambda r: f"{r:.1f}x",
                )
                if ratios_available
                else None
            )

            curve_df = filt_u[
                (filt_u["generator"] == "real_only")
                | (filt_u["synthetic_ratio"] == selected_ratio_overview)
            ].copy()

            if curve_df.empty:
                st.info("No rows match the current filter selection.")
            else:
                curve_df["scarcity_pct"] = format_scarcity_pct(curve_df["scarcity_level"])
                clfs = sorted(curve_df["classifier"].unique())
                fig, axes = plt.subplots(
                    1, len(clfs), figsize=(5.5 * len(clfs), 4.5), sharey=True
                )
                if len(clfs) == 1:
                    axes = [axes]
                for ax, clf in zip(axes, clfs):
                    sub = curve_df[curve_df["classifier"] == clf]
                    sns.lineplot(
                        data=sub,
                        x="scarcity_pct",
                        y=selected_metric,
                        hue="generator",
                        marker="o",
                        ax=ax,
                    )
                    ax.set_title(clf.replace("_", " ").title())
                    ax.set_xlabel("Real Training Data Scarcity (%)")
                    ax.set_ylabel(selected_metric.upper().replace("_", "-"))
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with st.expander("View Filtered Utility Results Table"):
                st.dataframe(filt_u, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 2: Synthetic-to-Real Ratio Analysis
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Synthetic-to-Real Augmentation Ratio Analysis (0.5x, 1.0x, 2.0x)")
        if utility_df is None or utility_df.empty:
            st.info("`results/utility_results.csv` is not available yet.")
        else:
            aug_df = utility_df[
                (utility_df["generator"] != "real_only")
                & utility_df["classifier"].isin(selected_classifiers)
                & utility_df["generator"].isin(selected_generators)
                & utility_df["scarcity_level"].isin(selected_scarcities)
            ].copy()

            if aug_df.empty:
                st.info("No augmented runs match the current filters.")
            elif "f1_delta" not in aug_df.columns:
                st.warning("Column `f1_delta` not found in `utility_results.csv`.")
            else:
                aug_df["scarcity_pct"] = (
                    format_scarcity_pct(aug_df["scarcity_level"]).astype(str) + "%"
                )
                clfs = sorted(aug_df["classifier"].unique())
                fig, axes = plt.subplots(
                    1, len(clfs), figsize=(5.5 * len(clfs), 4.5), sharey=True
                )
                if len(clfs) == 1:
                    axes = [axes]
                for ax, clf in zip(axes, clfs):
                    sub = aug_df[aug_df["classifier"] == clf]
                    sns.lineplot(
                        data=sub,
                        x="synthetic_ratio",
                        y="f1_delta",
                        hue="generator",
                        style="scarcity_pct",
                        marker="o",
                        ax=ax,
                    )
                    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
                    ax.set_title(clf.replace("_", " ").title())
                    ax.set_xlabel("Synthetic-to-Real Ratio")
                    ax.set_ylabel("F1 Delta vs. Real-Only")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.markdown("#### Mean F1 Delta by Generator & Ratio")
                pivot = (
                    aug_df.groupby(["generator", "synthetic_ratio"], as_index=False)[
                        ["f1", "f1_delta", "pr_auc", "roc_auc"]
                    ]
                    .mean()
                    .sort_values(["generator", "synthetic_ratio"])
                )
                st.dataframe(pivot, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Statistical Fidelity vs. Utility
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Statistical Fidelity & Utility Alignment")
        if fidelity_df is None or fidelity_df.empty:
            st.info("`results/fidelity_results.csv` is not available yet.")
        else:
            filt_f = fidelity_df[
                fidelity_df["generator"].isin(selected_generators)
                & fidelity_df["scarcity_level"].isin(selected_scarcities)
            ].copy()

            if filt_f.empty:
                st.info("No fidelity records match the current filters.")
            else:
                fidelity_metrics = [
                    m
                    for m in (
                        "mean_ks_stat",
                        "mean_norm_wasserstein",
                        "corr_matrix_mae",
                        "corr_matrix_frobenius",
                        "mean_cat_tvd",
                        "mean_cat_js_dist",
                    )
                    if m in filt_f.columns
                ]
                selected_fid_metric = st.selectbox(
                    "Fidelity Metric (lower = closer to real distribution)",
                    options=fidelity_metrics,
                    index=0,
                )

                col_a, col_b = st.columns(2)
                with col_a:
                    fig, ax = plt.subplots(figsize=(6.5, 4.5))
                    filt_f["scarcity_pct"] = format_scarcity_pct(filt_f["scarcity_level"])
                    sns.barplot(
                        data=filt_f,
                        x="scarcity_pct",
                        y=selected_fid_metric,
                        hue="generator",
                        ax=ax,
                    )
                    ax.set_title(f"{selected_fid_metric} by Scarcity & Generator")
                    ax.set_xlabel("Real Training Data Scarcity (%)")
                    ax.set_ylabel(selected_fid_metric)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                with col_b:
                    if utility_df is not None and not utility_df.empty:
                        aug_u = utility_df[
                            (utility_df["generator"] != "real_only")
                            & utility_df["classifier"].isin(selected_classifiers)
                        ]
                        merged = aug_u.merge(
                            filt_f,
                            on=["scarcity_level", "generator", "synthetic_ratio"],
                            how="inner",
                        )
                        if not merged.empty and "f1_delta" in merged.columns:
                            fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
                            sns.scatterplot(
                                data=merged,
                                x=selected_fid_metric,
                                y="f1_delta",
                                hue="generator",
                                style="classifier",
                                s=90,
                                ax=ax2,
                            )
                            ax2.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
                            ax2.set_title(f"{selected_fid_metric} vs. F1 Delta")
                            ax2.set_xlabel(selected_fid_metric)
                            ax2.set_ylabel("F1 Delta vs. Real-Only")
                            plt.tight_layout()
                            st.pyplot(fig2)
                            plt.close(fig2)
                        else:
                            st.info("Insufficient joined utility/fidelity data for scatter plot.")

                with st.expander("View Fidelity Results Table"):
                    st.dataframe(filt_f, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 4: Data Quality & Privacy Checks
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Data Quality & Privacy / Memorisation Checks")
        if privacy_df is None or privacy_df.empty:
            st.info("`results/privacy_results.csv` is not available yet.")
        else:
            filt_p = privacy_df[
                privacy_df["generator"].isin(selected_generators)
                & privacy_df["scarcity_level"].isin(selected_scarcities)
            ].copy()

            if filt_p.empty:
                st.info("No privacy records match the current filters.")
            else:
                st.caption(
                    "`dcr_train_to_test_ratio < 1.0` indicates synthetic records are closer to "
                    "real training records than to unseen test records (potential memorisation risk)."
                )
                key_cols = [
                    c
                    for c in (
                        "invalid_record_rate",
                        "exact_real_match_rate",
                        "synth_internal_dup_rate",
                        "dcr_train_to_test_ratio",
                    )
                    if c in filt_p.columns
                ]

                summary_p = (
                    filt_p.groupby("generator", as_index=False)[key_cols]
                    .mean()
                    .melt(id_vars="generator", var_name="metric", value_name="value")
                )
                fig, ax = plt.subplots(figsize=(8.5, 4.6))
                sns.barplot(data=summary_p, x="metric", y="value", hue="generator", ax=ax)
                ax.set_title("Mean Quality & Privacy Metrics Across Selected Conditions")
                ax.set_xlabel("")
                ax.set_ylabel("Value / Rate")
                plt.xticks(rotation=12)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                with st.expander("View Privacy & Quality Results Table"):
                    st.dataframe(filt_p, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 5: Explainability & Generated Figures
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("SHAP Explainability & Generated Summary Figures")
        fig_dir = cfg.figures_dir
        if not fig_dir.exists():
            st.info(f"Figures directory `{fig_dir}` does not exist yet.")
        else:
            png_files = sorted(fig_dir.glob("*.png"))
            if not png_files:
                st.info(f"No `.png` figures found in `{fig_dir}`.")
            else:
                shap_figs = [p for p in png_files if "shap" in p.name.lower()]
                other_figs = [p for p in png_files if "shap" not in p.name.lower()]

                if shap_figs:
                    st.markdown("#### SHAP Feature Importance Comparisons")
                    cols = st.columns(min(2, len(shap_figs)))
                    for idx, fig_path in enumerate(shap_figs):
                        with cols[idx % len(cols)]:
                            st.image(
                                str(fig_path),
                                caption=fig_path.name,
                                use_container_width=True,
                            )

                if other_figs:
                    st.markdown("#### Experiment Summary Figures")
                    selected_fig = st.selectbox(
                        "Select a generated figure",
                        options=other_figs,
                        format_func=lambda p: p.name,
                    )
                    if selected_fig is not None:
                        st.image(
                            str(selected_fig),
                            caption=selected_fig.name,
                            use_container_width=True,
                        )

        report_path = cfg.results_dir / "summary_report.md"
        if report_path.exists():
            with st.expander("View Generated Summary Report (summary_report.md)"):
                st.markdown(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
