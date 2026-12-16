"""End-to-end experiment runner for synthetic data generation under data scarcity.

Usage:
    python -m experiments.run_experiments
    python -m experiments.run_experiments --quick
    python -m experiments.run_experiments --dataset credit_g
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import pandas as pd

from src.config import ExperimentConfig
from src.data_loader import SUPPORTED_DATASETS, load_dataset
from src.evaluate_fidelity import evaluate_statistical_fidelity
from src.evaluate_privacy import evaluate_quality_and_privacy
from src.evaluate_utility import evaluate_classifier
from src.explainability import compute_shap_importance
from src.generators import generate_synthetic_data
from src.models import build_classifier
from src.preprocessing import create_scarcity_splits, impute_and_clip_for_generation
from src.visualization import (
    plot_fidelity_vs_utility,
    plot_privacy_summary,
    plot_ratio_effect,
    plot_shap_comparison,
    plot_utility_vs_scarcity,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the experiment pipeline."""
    parser = argparse.ArgumentParser(
        description="Run synthetic data scarcity experiments."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=ExperimentConfig.dataset_name,
        choices=list(SUPPORTED_DATASETS.keys()),
        help="Dataset to evaluate (default: credit_g).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke-test configuration (fewer epochs, 10%% and 25%% scarcity, 0.5x and 1.0x ratios).",
    )
    return parser.parse_args()


def _build_summary_report(
    cfg: ExperimentConfig,
    df_shape: tuple[int, int],
    train_pool_size: int,
    test_size: int,
    minority_rate: float,
    utility_df: pd.DataFrame,
    fidelity_df: pd.DataFrame,
    privacy_df: pd.DataFrame,
    shap_summaries: dict[str, str],
) -> str:
    """Format a markdown summary report of experiment findings."""
    lines: list[str] = [
        "# Synthetic Data Generation for Data-Scarce Models — Summary Report",
        "",
        "## 1. Dataset & Experimental Setup",
        f"- **Dataset**: `{cfg.dataset_name}` ({df_shape[0]} rows, {df_shape[1] - 1} features + target)",
        f"- **Train pool**: {train_pool_size} rows | **Held-out test set**: {test_size} rows",
        f"- **Positive/minority class rate**: {minority_rate:.3f}",
        f"- **Scarcity levels**: {', '.join(f'{int(round(s * 100))}%' for s in cfg.scarcity_levels)}",
        f"- **Generators**: {', '.join(cfg.generators)}",
        f"- **Synthetic-to-real ratios**: {', '.join(f'{r}x' for r in cfg.synthetic_ratios)}",
        f"- **Classifiers**: {', '.join(cfg.classifiers)}",
        f"- **Epochs**: CTGAN={cfg.ctgan_epochs}, TVAE={cfg.tvae_epochs}",
        "",
        "## 2. Real-Only Baseline Performance (Held-Out Test Set)",
        "",
    ]

    baselines = utility_df[utility_df["generator"] == "real_only"].copy()
    if not baselines.empty:
        baselines["scarcity_pct"] = (baselines["scarcity_level"] * 100).round().astype(int)
        lines.append("| Scarcity (%) | Classifier | F1 | ROC-AUC | PR-AUC |")
        lines.append("|---:|---|---:|---:|---:|")
        for _, row in baselines.sort_values(["scarcity_pct", "classifier"]).iterrows():
            lines.append(
                f"| {int(row['scarcity_pct'])}% | {row['classifier']} | "
                f"{row['f1']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} |"
            )
        lines.append("")

    lines.append("## 3. Best Augmented Configuration per Scarcity & Classifier")
    lines.append("")
    aug = utility_df[utility_df["generator"] != "real_only"].copy()
    if not aug.empty:
        aug["scarcity_pct"] = (aug["scarcity_level"] * 100).round().astype(int)
        best_rows = (
            aug.sort_values("f1", ascending=False)
            .groupby(["scarcity_pct", "classifier"], as_index=False)
            .first()
        )
        lines.append("| Scarcity (%) | Classifier | Best Generator | Ratio | F1 | F1 Delta |")
        lines.append("|---:|---|---|---:|---:|---:|")
        for _, row in best_rows.sort_values(["scarcity_pct", "classifier"]).iterrows():
            lines.append(
                f"| {int(row['scarcity_pct'])}% | {row['classifier']} | {row['generator']} | "
                f"{row['synthetic_ratio']}x | {row['f1']:.4f} | {row['f1_delta']:+.4f} |"
            )
        lines.append("")

    lines.append("## 4. Mean Statistical Fidelity by Generator")
    lines.append("")
    if not fidelity_df.empty:
        fid_summary = fidelity_df.groupby("generator", as_index=False)[
            ["mean_ks_stat", "mean_norm_wasserstein", "mean_cat_tvd", "corr_matrix_mae"]
        ].mean()
        lines.append("| Generator | Mean KS Stat | Norm Wasserstein | Mean Cat TVD | Corr Matrix MAE |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, row in fid_summary.iterrows():
            lines.append(
                f"| {row['generator']} | {row['mean_ks_stat']:.4f} | "
                f"{row['mean_norm_wasserstein']:.4f} | {row['mean_cat_tvd']:.4f} | "
                f"{row['corr_matrix_mae']:.4f} |"
            )
        lines.append("")

    lines.append("## 5. Mean Quality & Privacy Checks by Generator")
    lines.append("")
    if not privacy_df.empty:
        priv_summary = privacy_df.groupby("generator", as_index=False)[
            [
                "invalid_record_rate",
                "synth_internal_dup_rate",
                "exact_real_match_rate",
                "dcr_train_to_test_ratio",
            ]
        ].mean()
        lines.append(
            "| Generator | Invalid Rate | Internal Dup Rate | Exact Match Rate | DCR Train/Test Ratio |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for _, row in priv_summary.iterrows():
            lines.append(
                f"| {row['generator']} | {row['invalid_record_rate']:.4f} | "
                f"{row['synth_internal_dup_rate']:.4f} | {row['exact_real_match_rate']:.4f} | "
                f"{row['dcr_train_to_test_ratio']:.4f} |"
            )
        lines.append("")

    if shap_summaries:
        lines.append("## 6. SHAP Feature Importance Comparison (25% Scarcity)")
        lines.append("")
        for clf_name, summary_text in shap_summaries.items():
            lines.append(f"- **{clf_name}**: {summary_text}")
        lines.append("")

    return "\n".join(lines)


def run_pipeline(cfg: ExperimentConfig) -> None:
    """Execute the full scarcity, generation, evaluation, SHAP, and plotting pipeline."""
    t_start = time.time()
    cfg.ensure_dirs()

    print(f"[1/6] Loading dataset '{cfg.dataset_name}'...")
    df, target_col = load_dataset(cfg.dataset_name, cfg.data_raw_dir)
    print(
        f"      Loaded {len(df)} rows, {df.shape[1] - 1} features, "
        f"minority rate={(df[target_col] == 1).mean():.3f}"
    )

    print("[2/6] Creating held-out test set and scarcity splits...")
    splits = create_scarcity_splits(
        df=df,
        target_col=target_col,
        test_size=cfg.test_size,
        scarcity_levels=cfg.scarcity_levels,
        random_seed=cfg.random_seed,
    )

    utility_records: list[dict] = []
    fidelity_records: list[dict] = []
    privacy_records: list[dict] = []

    # Cache clean real subsets & fitted real-only pipelines at 25% scarcity for SHAP
    clean_subsets: dict[float, tuple[pd.DataFrame, pd.DataFrame]] = {}
    baseline_f1: dict[tuple[float, str], float] = {}
    shap_target_scarcity = 0.25 if 0.25 in cfg.scarcity_levels else cfg.scarcity_levels[0]
    real_pipelines_for_shap: dict[str, object] = {}
    best_aug_for_shap: dict[str, dict] = {}

    print("[3/6] Evaluating real-only baselines...")
    for frac in cfg.scarcity_levels:
        raw_sub = splits.subsets[frac]
        real_train_clean, test_clean = impute_and_clip_for_generation(
            raw_sub, splits.test_df, target_col
        )
        clean_subsets[frac] = (real_train_clean, test_clean)

        for clf_name in cfg.classifiers:
            pipe = build_classifier(
                clf_name, real_train_clean, target_col, random_seed=cfg.random_seed
            )
            metrics = evaluate_classifier(pipe, real_train_clean, test_clean, target_col)
            baseline_f1[(frac, clf_name)] = metrics["f1"]

            if frac == shap_target_scarcity:
                real_pipelines_for_shap[clf_name] = pipe

            utility_records.append(
                {
                    "dataset": cfg.dataset_name,
                    "scarcity_level": frac,
                    "generator": "real_only",
                    "synthetic_ratio": 0.0,
                    "classifier": clf_name,
                    "n_real": len(real_train_clean),
                    "n_synth": 0,
                    **metrics,
                    "f1_delta": 0.0,
                }
            )

    print("[4/6] Generating synthetic data and evaluating fidelity, privacy, and utility...")
    for frac in cfg.scarcity_levels:
        real_train_clean, test_clean = clean_subsets[frac]
        scarcity_pct = int(round(frac * 100))

        for gen_name in cfg.generators:
            epochs = cfg.ctgan_epochs if gen_name == "ctgan" else cfg.tvae_epochs

            for ratio in cfg.synthetic_ratios:
                num_synth = max(1, int(round(len(real_train_clean) * ratio)))
                print(
                    f"      scarcity={scarcity_pct}% | gen={gen_name} | "
                    f"ratio={ratio}x (n_real={len(real_train_clean)}, n_synth={num_synth})"
                )
                synth_df = generate_synthetic_data(
                    train_df=real_train_clean,
                    target_col=target_col,
                    generator_name=gen_name,
                    num_samples=num_synth,
                    epochs=epochs,
                    batch_size=cfg.batch_size,
                    random_seed=cfg.random_seed,
                )

                synth_path = (
                    cfg.synthetic_dir
                    / f"{cfg.dataset_name}_scarcity{scarcity_pct}_{gen_name}_ratio{ratio}.csv"
                )
                synth_df.to_csv(synth_path, index=False)

                fid_metrics = evaluate_statistical_fidelity(
                    real_train_clean, synth_df, target_col
                )
                fidelity_records.append(
                    {
                        "dataset": cfg.dataset_name,
                        "scarcity_level": frac,
                        "generator": gen_name,
                        "synthetic_ratio": ratio,
                        "n_real": len(real_train_clean),
                        "n_synth": len(synth_df),
                        **fid_metrics,
                    }
                )

                priv_metrics = evaluate_quality_and_privacy(
                    real_train_clean, test_clean, synth_df, target_col
                )
                privacy_records.append(
                    {
                        "dataset": cfg.dataset_name,
                        "scarcity_level": frac,
                        "generator": gen_name,
                        "synthetic_ratio": ratio,
                        "n_real": len(real_train_clean),
                        "n_synth": len(synth_df),
                        **priv_metrics,
                    }
                )

                augmented_train = pd.concat(
                    [real_train_clean, synth_df], ignore_index=True
                )

                for clf_name in cfg.classifiers:
                    pipe = build_classifier(
                        clf_name, augmented_train, target_col, random_seed=cfg.random_seed
                    )
                    metrics = evaluate_classifier(
                        pipe, augmented_train, test_clean, target_col
                    )
                    base_f1 = baseline_f1[(frac, clf_name)]
                    f1_delta = metrics["f1"] - base_f1

                    utility_records.append(
                        {
                            "dataset": cfg.dataset_name,
                            "scarcity_level": frac,
                            "generator": gen_name,
                            "synthetic_ratio": ratio,
                            "classifier": clf_name,
                            "n_real": len(real_train_clean),
                            "n_synth": len(synth_df),
                            **metrics,
                            "f1_delta": f1_delta,
                        }
                    )

                    if frac == shap_target_scarcity:
                        prev_best = best_aug_for_shap.get(clf_name)
                        if prev_best is None or metrics["f1"] > prev_best["f1"]:
                            best_aug_for_shap[clf_name] = {
                                "f1": metrics["f1"],
                                "pipeline": pipe,
                                "aug_train": augmented_train,
                                "label": f"{gen_name} ({ratio}x)",
                            }

    utility_df = pd.DataFrame(utility_records)
    fidelity_df = pd.DataFrame(fidelity_records)
    privacy_df = pd.DataFrame(privacy_records)

    utility_df.to_csv(cfg.results_dir / "utility_results.csv", index=False)
    fidelity_df.to_csv(cfg.results_dir / "fidelity_results.csv", index=False)
    privacy_df.to_csv(cfg.results_dir / "privacy_results.csv", index=False)

    print("[5/6] Computing SHAP feature importances and generating figures...")
    real_shap_train, shap_test_clean = clean_subsets[shap_target_scarcity]
    shap_summaries: dict[str, str] = {}

    for clf_name in cfg.classifiers:
        real_pipe = real_pipelines_for_shap.get(clf_name)
        best_aug = best_aug_for_shap.get(clf_name)
        if real_pipe is None or best_aug is None:
            continue

        real_shap = compute_shap_importance(
            fitted_pipeline=real_pipe,
            background_df=real_shap_train,
            eval_df=shap_test_clean,
            target_col=target_col,
            model_name=clf_name,
        )
        aug_shap = compute_shap_importance(
            fitted_pipeline=best_aug["pipeline"],
            background_df=best_aug["aug_train"],
            eval_df=shap_test_clean,
            target_col=target_col,
            model_name=clf_name,
        )
        plot_shap_comparison(
            real_shap=real_shap,
            aug_shap=aug_shap,
            aug_label=best_aug["label"],
            out_path=cfg.figures_dir / f"shap_comparison_{clf_name}.png",
            top_k=10,
        )
        top_real = ", ".join(real_shap.head(3)["feature"].tolist())
        top_aug = ", ".join(aug_shap.head(3)["feature"].tolist())
        shap_summaries[clf_name] = (
            f"Best augmented={best_aug['label']} (F1={best_aug['f1']:.4f}); "
            f"top-3 real=[{top_real}] vs augmented=[{top_aug}]"
        )

    plot_utility_vs_scarcity(utility_df, cfg.figures_dir / "utility_vs_scarcity.png")
    plot_ratio_effect(utility_df, cfg.figures_dir / "ratio_effect.png")
    plot_fidelity_vs_utility(
        utility_df, fidelity_df, cfg.figures_dir / "fidelity_vs_utility.png"
    )
    plot_privacy_summary(privacy_df, cfg.figures_dir / "privacy_summary.png")

    print("[6/6] Writing summary_report.md...")
    report_text = _build_summary_report(
        cfg=cfg,
        df_shape=df.shape,
        train_pool_size=len(splits.train_pool),
        test_size=len(splits.test_df),
        minority_rate=float((df[target_col] == 1).mean()),
        utility_df=utility_df,
        fidelity_df=fidelity_df,
        privacy_df=privacy_df,
        shap_summaries=shap_summaries,
    )
    (cfg.results_dir / "summary_report.md").write_text(report_text, encoding="utf-8")

    elapsed = time.time() - t_start
    print(f"Done in {elapsed:.1f}s. Results saved to {cfg.results_dir}")


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    cfg = ExperimentConfig(dataset_name=args.dataset)
    if args.quick:
        cfg = replace(
            cfg,
            scarcity_levels=(0.10, 0.25),
            synthetic_ratios=(0.5, 1.0),
            ctgan_epochs=10,
            tvae_epochs=10,
        )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
