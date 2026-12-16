"""Seeds the verified precomputed credit_g benchmark into SQLite as a Sample Experiment."""

import pandas as pd

from backend.persistence.repository import Repository, new_id
from backend.services.dataset_service import DatasetService
from backend.services.experiment_service import ExperimentService
from src.config import ExperimentConfig


def ensure_demo_benchmark_seeded(repo: Repository, config: ExperimentConfig | None = None) -> None:
    """Import results/*.csv from the verified credit_g run if no demo run exists yet."""
    cfg = config or ExperimentConfig()
    util_path = cfg.results_dir / "utility_results.csv"
    fid_path = cfg.results_dir / "fidelity_results.csv"
    priv_path = cfg.results_dir / "privacy_results.csv"
    if not util_path.exists():
        return

    # Check if demo run already seeded
    for r in repo.list_runs():
        if r["is_demo"]:
            return

    proj = repo.ensure_default_project()
    ds_svc = DatasetService(repo, cfg)
    existing_ds = repo.get_dataset_by_name(proj["id"], "credit_g")
    if existing_ds:
        versions = repo.list_dataset_versions(existing_ds["id"])
        version = versions[0]
    else:
        reg = ds_svc.register_sample("credit_g", proj["id"])
        version = reg["version"]

    exp_svc = ExperimentService(repo, cfg)
    created = exp_svc.create_validated_experiment(
        {
            "project_id": proj["id"],
            "dataset_version_id": version["id"],
            "name": "Sample Experiment: German Credit (credit_g) Scarcity Benchmark",
            "description": "Precomputed benchmark from experiments/run_experiments.py across 10%–75% scarcity, 3 generators, 3 ratios, and 3 classifiers.",
            "target_column": "target",
            "positive_class": "1",
            "scarcity_levels": [0.1, 0.25, 0.5, 0.75],
            "generators": ["gaussian_copula", "ctgan", "tvae"],
            "synthetic_ratios": [0.5, 1.0, 2.0],
            "classifiers": ["logistic_regression", "random_forest", "xgboost"],
            "repetitions": 1,
            "epochs": 100,
            "primary_metric": "f1",
            "master_seed": 42,
        }
    )
    exp = created["experiment"]
    run = repo.create_run(
        experiment_id=exp["id"],
        master_seed=42,
        protocol={
            "split_protocol": "Precomputed benchmark: 80% train pool / 20% held-out test set (1 repetition, seed=42).",
            "repetitions": 1,
            "threshold_policy": "fixed_0.5",
        },
        software_versions={"source": "experiments/run_experiments.py"},
        is_demo=True,
    )

    util_df = pd.read_csv(util_path)
    fid_df = pd.read_csv(fid_path) if fid_path.exists() else pd.DataFrame()
    priv_df = pd.read_csv(priv_path) if priv_path.exists() else pd.DataFrame()

    jobs: list[dict] = []
    metric_rows: list[dict] = []
    diag_rows: list[dict] = []

    for _, row in util_df.iterrows():
        gen = None if str(row["generator"]) == "real_only" else str(row["generator"])
        ratio = None if gen is None else float(row["synthetic_ratio"])
        sc = float(row["scarcity_level"])
        clf = str(row["classifier"])
        jid = new_id("job")
        jobs.append(
            {
                "id": jid,
                "scarcity_level": sc,
                "repetition_index": 0,
                "generator_name": gen,
                "synthetic_ratio": ratio,
                "classifier_name": clf,
                "status": "COMPLETED",
                "progress_stage": "completed",
            }
        )
        for mname in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            if mname in row and pd.notnull(row[mname]):
                metric_rows.append(
                    {
                        "run_id": run["id"],
                        "run_job_id": jid,
                        "evaluation_split": "precomputed_test",
                        "metric_name": mname,
                        "metric_value": float(row[mname]),
                        "support": {"n_real": int(row["n_real"]), "n_synth": int(row["n_synth"])},
                    }
                )
        if gen is not None and not fid_df.empty:
            fmatch = fid_df[
                (fid_df["generator"] == gen)
                & (fid_df["scarcity_level"] == sc)
                & (fid_df["synthetic_ratio"] == ratio)
            ]
            if not fmatch.empty:
                frow = fmatch.iloc[0].to_dict()
                diag_rows.append(
                    {
                        "run_id": run["id"],
                        "run_job_id": jid,
                        "dimension": "fidelity",
                        "diagnostic_name": "statistical_fidelity",
                        "value": {
                            "mean_ks_stat": float(frow.get("mean_ks_stat", 0)),
                            "mean_norm_wasserstein": float(frow.get("mean_norm_wasserstein", 0)),
                            "corr_matrix_mae": float(frow.get("corr_matrix_mae", 0)),
                        },
                    }
                )
        if gen is not None and not priv_df.empty:
            pmatch = priv_df[
                (priv_df["generator"] == gen)
                & (priv_df["scarcity_level"] == sc)
                & (priv_df["synthetic_ratio"] == ratio)
            ]
            if not pmatch.empty:
                prow = pmatch.iloc[0].to_dict()
                diag_rows.append(
                    {
                        "run_id": run["id"],
                        "run_job_id": jid,
                        "dimension": "quality",
                        "diagnostic_name": "data_quality",
                        "value": {
                            "invalid_record_rate": float(prow.get("invalid_record_rate", 0)),
                            "synth_internal_dup_rate": float(prow.get("synth_internal_dup_rate", 0)),
                        },
                    }
                )
                diag_rows.append(
                    {
                        "run_id": run["id"],
                        "run_job_id": jid,
                        "dimension": "privacy",
                        "diagnostic_name": "privacy_risk_dcr",
                        "value": {
                            "exact_real_match_rate": float(prow.get("exact_real_match_rate", 0)),
                            "dcr_train_median": float(prow.get("dcr_train_median", 0)),
                            "dcr_test_median": float(prow.get("dcr_test_median", 0)),
                            "dcr_train_to_test_ratio": float(prow.get("dcr_train_to_test_ratio", 0)),
                        },
                    }
                )

    repo.create_run_jobs(run["id"], jobs)
    repo.insert_metric_results(metric_rows)
    repo.insert_diagnostic_results(diag_rows)
    repo.update_run_status(run["id"], "COMPLETED", "completed", started=True, completed=True)
    repo.add_run_event(
        run["id"],
        "INFO",
        "demo_seed",
        "Imported verified precomputed credit_g benchmark (120 rows) as Sample Experiment.",
    )
