"""Persisted background execution engine for ScarcityLab Augmentation Lab & Standalone Studio."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from backend.persistence.repository import Repository, new_id, utc_now
from backend.services.recommendation_service import select_candidates
from src.config import ExperimentConfig
from src.evaluate_fidelity import evaluate_statistical_fidelity
from src.evaluate_privacy import evaluate_quality_and_privacy
from src.evaluate_utility import evaluate_classifier
from src.explainability import compute_shap_importance
from src.generators import generate_synthetic_data, run_generator_adapter
from src.models import build_classifier
from src.pii_scanner import apply_pii_actions
from src.preprocessing import create_auditable_dev_test_split, impute_and_clip_for_generation


def _software_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for pkg in ("pandas", "numpy", "scikit-learn", "xgboost", "sdv", "shap"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unknown"
    return versions


class ExperimentWorker:
    """Executes persisted ExperimentRuns in a background ThreadPoolExecutor."""

    def __init__(self, repo: Repository, config: ExperimentConfig | None = None) -> None:
        self.repo = repo
        self.config = config or ExperimentConfig()
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.artifacts_dir = self.config.results_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def launch_run(self, experiment_id: str) -> dict[str, Any]:
        exp = self.repo.get_experiment(experiment_id)
        if not exp:
            raise ValueError(f"Experiment '{experiment_id}' not found.")

        for r in self.repo.list_runs(experiment_id):
            if r["status"] in ("QUEUED", "RUNNING") and not r["is_demo"]:
                return r

        cfg = exp["configuration"]
        mode = cfg.get("mode") or exp.get("mode") or "augmentation"
        has_target = bool(cfg.get("has_target", bool(exp.get("target_column"))))
        master_seed = int(cfg.get("master_seed", 42))

        protocol = {
            "mode": mode,
            "has_target": has_target,
            "split_protocol": (
                "Standalone Studio: 80% development / 20% sealed final test; generators fitted on development training fold only; "
                + ("TSTR validation + frozen final-test evaluation." if has_target else "targetless fidelity, validity, and privacy evaluation.")
                if mode == "standalone"
                else "Augmentation Lab: 80% development / 20% sealed final test; repeated stratified 80/20 train/validation within development; frozen final-test evaluation on selected candidate."
            ),
            "test_size": cfg.get("test_size", 0.20),
            "val_size_within_dev": cfg.get("val_size_within_dev", 0.20),
            "repetitions": cfg.get("repetitions", 3 if mode == "augmentation" else 1),
            "requested_rows": cfg.get("requested_rows"),
            "threshold_policy": cfg.get("threshold_policy", "fixed_0.5"),
        }
        run = self.repo.create_run(
            experiment_id=experiment_id,
            master_seed=master_seed,
            protocol=protocol,
            software_versions=_software_versions(),
            is_demo=False,
        )

        jobs: list[dict[str, Any]] = []
        reps = int(cfg.get("repetitions", 1))
        scarcities = cfg.get("scarcity_levels", [1.0])
        generators = cfg.get("generators", ["gaussian_copula"])
        ratios = cfg.get("synthetic_ratios", [1.0])
        classifiers = cfg.get("classifiers", []) if has_target else []

        for rep in range(reps):
            for scarcity in scarcities:
                for clf in classifiers:
                    jobs.append(
                        {
                            "id": new_id("job"),
                            "scarcity_level": float(scarcity),
                            "repetition_index": rep,
                            "generator_name": None,
                            "synthetic_ratio": None,
                            "classifier_name": clf,
                            "status": "QUEUED",
                            "progress_stage": "queued",
                        }
                    )
                for gen in generators:
                    for ratio in ratios:
                        if classifiers:
                            for clf in classifiers:
                                jobs.append(
                                    {
                                        "id": new_id("job"),
                                        "scarcity_level": float(scarcity),
                                        "repetition_index": rep,
                                        "generator_name": gen,
                                        "synthetic_ratio": float(ratio),
                                        "classifier_name": clf,
                                        "status": "QUEUED",
                                        "progress_stage": "queued",
                                    }
                                )
                        else:
                            # Targetless Standalone Studio job
                            jobs.append(
                                {
                                    "id": new_id("job"),
                                    "scarcity_level": float(scarcity),
                                    "repetition_index": rep,
                                    "generator_name": gen,
                                    "synthetic_ratio": float(ratio),
                                    "classifier_name": "none",
                                    "status": "QUEUED",
                                    "progress_stage": "queued",
                                }
                            )

        self.repo.create_run_jobs(run["id"], jobs)
        self.repo.add_run_event(
            run["id"], "INFO", "queued", f"Queued {len(jobs)} jobs for {mode} experiment '{exp['name']}'."
        )
        self.executor.submit(self._execute_run, run["id"])
        return self.repo.get_run(run["id"])  # type: ignore[return-value]

    def retry_failed(self, run_id: str) -> dict[str, Any] | None:
        run = self.repo.get_run(run_id)
        if not run:
            return None
        jobs = self.repo.list_run_jobs(run_id)
        failed = [j for j in jobs if j["status"] == "FAILED"]
        if not failed:
            return run
        for j in failed:
            self.repo.update_job_status(j["id"], "QUEUED", "queued")
        self.repo.update_run_status(run_id, "QUEUED", "retrying")
        self.repo.add_run_event(run_id, "INFO", "retry", f"Re-queued {len(failed)} failed job(s).")
        self.executor.submit(self._execute_run, run_id)
        return self.repo.get_run(run_id)

    def _is_cancelled(self, run_id: str) -> bool:
        r = self.repo.get_run(run_id)
        return bool(r and r["cancel_requested"])

    def _save_artifact_file(
        self,
        run_id: str,
        job_id: str | None,
        artifact_type: str,
        filename: str,
        content_bytes: bytes,
        mime_type: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        run_dir = self.artifacts_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        dest = (run_dir / safe_name).resolve()
        dest.write_bytes(content_bytes)
        sha = hashlib.sha256(content_bytes).hexdigest()
        return self.repo.create_artifact(
            run_id=run_id,
            run_job_id=job_id,
            artifact_type=artifact_type,
            storage_path=str(dest),
            filename=safe_name,
            mime_type=mime_type,
            size_bytes=len(content_bytes),
            sha256=sha,
            metadata=metadata,
        )

    def _execute_run(self, run_id: str) -> None:
        run = self.repo.get_run(run_id)
        if not run:
            return
        exp = self.repo.get_experiment(run["experiment_id"])
        if not exp:
            self.repo.update_run_status(run_id, "FAILED", "failed", "Experiment missing.", completed=True)
            return

        version = self.repo.get_dataset_version(exp["dataset_version_id"])
        if not version:
            self.repo.update_run_status(run_id, "FAILED", "failed", "Dataset version missing.", completed=True)
            return

        self.repo.update_run_status(run_id, "RUNNING", "validating_dataset", started=True)
        self.repo.add_run_event(run_id, "INFO", "validating_dataset", "Loading dataset and applying PII/schema rules.")

        try:
            cfg = exp["configuration"]
            mode = cfg.get("mode") or exp.get("mode") or "augmentation"
            has_target = bool(cfg.get("has_target", bool(exp.get("target_column"))))
            target_col: str | None = exp["target_column"] if has_target else None
            pos_class = str(exp["positive_class"])
            master_seed = int(run["master_seed"])
            requested_rows = cfg.get("requested_rows")

            df = pd.read_csv(version["file_path"]).copy()
            df, pii_msgs = apply_pii_actions(df, version.get("pii_actions"), target_col=target_col or "")
            for m in pii_msgs:
                self.repo.add_run_event(run_id, "INFO", "pii_shield", m)

            excluded = [c for c in cfg.get("excluded_columns", []) if c in df.columns and c != target_col]
            if excluded:
                df = df.drop(columns=excluded)
                self.repo.add_run_event(run_id, "INFO", "preprocessing", f"Excluded columns: {', '.join(excluded)}.")

            if cfg.get("split_composite_bp", True):
                for col in list(df.columns):
                    if col == target_col or not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                        continue
                    non_null = df[col].dropna().astype(str).str.strip()
                    if len(non_null) > 0 and float(non_null.str.match(r"^\d{2,3}\s*/\s*\d{2,3}$").mean()) >= 0.70:
                        parts = df[col].astype(str).str.extract(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$")
                        df[f"{col}_systolic"] = pd.to_numeric(parts[0], errors="coerce")
                        df[f"{col}_diastolic"] = pd.to_numeric(parts[1], errors="coerce")
                        df = df.drop(columns=[col])
                        self.repo.add_run_event(
                            run_id,
                            "INFO",
                            "preprocessing",
                            f"Split composite feature '{col}' into numeric '{col}_systolic' and '{col}_diastolic'.",
                        )

            target_label_map: dict[str, int] = {}
            if target_col is not None:
                df = df.dropna(subset=[target_col]).reset_index(drop=True)
                uniq = sorted({str(v) for v in df[target_col].unique()})
                if len(uniq) == 2:
                    other = [u for u in uniq if u != pos_class][0]
                    target_label_map = {other: 0, pos_class: 1}
                else:
                    target_label_map = {lbl: idx for idx, lbl in enumerate(uniq)}
                df[target_col] = df[target_col].astype(str).map(target_label_map).astype(int)

            # 1. Auditable 80% development / 20% sealed final test split
            dev_df, sealed_test_df, split_plan = create_auditable_dev_test_split(
                df,
                target_col=target_col,
                test_size=float(cfg.get("test_size", 0.20)),
                random_seed=master_seed,
            )
            self.repo.add_run_event(
                run_id,
                "INFO",
                "creating_split_plan",
                f"Created auditable sealed split (stratified={split_plan.stratified}): "
                f"{len(dev_df)} development rows, {len(sealed_test_df)} sealed final-test rows.",
            )

            jobs = self.repo.list_run_jobs(run_id)
            queued_jobs = [j for j in jobs if j["status"] == "QUEUED"]

            synth_cache: dict[tuple[int, float, str, float], dict[str, Any]] = {}
            split_cache: dict[tuple[int, float], tuple[pd.DataFrame, pd.DataFrame]] = {}

            for job in queued_jobs:
                if self._is_cancelled(run_id):
                    self.repo.update_job_status(job["id"], "CANCELLED", "cancelled")
                    continue

                rep = int(job["repetition_index"])
                scarcity = float(job["scarcity_level"])
                gen = job["generator_name"]
                ratio = job["synthetic_ratio"]
                clf_name = job["classifier_name"]
                rep_seed = master_seed + rep * 101

                self.repo.update_job_status(job["id"], "RUNNING", "preparing_split", started=True)

                try:
                    if (rep, scarcity) not in split_cache:
                        strat_dev = dev_df[target_col] if (target_col and dev_df[target_col].value_counts().min() >= 2) else None
                        train_fold, val_fold = train_test_split(
                            dev_df,
                            test_size=float(cfg.get("val_size_within_dev", 0.20)),
                            stratify=strat_dev,
                            random_state=rep_seed,
                        )
                        if scarcity < 1.0:
                            strat_tf = train_fold[target_col] if (target_col and train_fold[target_col].value_counts().min() >= 2) else None
                            sub_train, _ = train_test_split(
                                train_fold,
                                train_size=scarcity,
                                stratify=strat_tf,
                                random_state=rep_seed,
                            )
                        else:
                            sub_train = train_fold
                        real_train, val_clean = impute_and_clip_for_generation(
                            sub_train.reset_index(drop=True),
                            val_fold.reset_index(drop=True),
                            target_col,
                        )
                        split_cache[(rep, scarcity)] = (real_train, val_clean)

                    real_train, val_clean = split_cache[(rep, scarcity)]

                    if gen is None and target_col is not None:
                        # Real-only baseline job
                        self.repo.update_job_status(job["id"], "RUNNING", "fitting_classifier")
                        pipe = build_classifier(clf_name, real_train, target_col, rep_seed)
                        metrics = evaluate_classifier(pipe, real_train, val_clean, target_col)
                        cm = self._safe_confusion(pipe, val_clean, target_col)
                        self._persist_utility_metrics(run_id, job["id"], "validation", metrics, cm, len(real_train), 0)

                        if rep == 0:
                            self._persist_shap(run_id, job["id"], pipe, real_train, val_clean, target_col, clf_name)

                        self.repo.update_job_status(job["id"], "COMPLETED", "completed", completed=True)
                    else:
                        # Candidate generation job
                        cache_key = (rep, scarcity, str(gen), float(ratio or 1.0))
                        if cache_key not in synth_cache:
                            self.repo.update_run_status(run_id, "RUNNING", f"generating_{gen}")
                            self.repo.update_job_status(job["id"], "RUNNING", "fitting_generator")

                            minority_only = (mode == "augmentation") and (cfg.get("balancing_mode") == "minority_50_50")
                            if mode == "standalone" and requested_rows is not None:
                                n_synth = int(requested_rows)
                            elif minority_only and target_col is not None:
                                n_maj = int((real_train[target_col] == 0).sum())
                                n_min = int((real_train[target_col] == 1).sum())
                                n_synth = max(1, n_maj - n_min) if n_maj > n_min else max(1, int(round(float(ratio or 1.0) * len(real_train))))
                            else:
                                n_synth = max(1, int(round(float(ratio or 1.0) * len(real_train))))

                            if gen == "smote" and minority_only and target_col is not None and int((real_train[target_col] == 1).sum()) < 2:
                                raise ValueError("SMOTE skipped: fewer than 2 minority-class rows in this training subset.")

                            gen_res = run_generator_adapter(
                                train_df=real_train,
                                target_col=target_col,
                                generator_name=str(gen),
                                num_samples=n_synth,
                                epochs=int(cfg.get("epochs", 50)),
                                batch_size=self.config.batch_size,
                                random_seed=rep_seed,
                                minority_only=minority_only,
                                training_dataset_ref=f"{version['id']}:rep{rep}:s{int(round(scarcity*100))}",
                                generate_fn=generate_synthetic_data,
                            )
                            if gen_res.errors:
                                raise RuntimeError("; ".join(gen_res.errors))
                            for w in gen_res.warnings:
                                self.repo.add_run_event(run_id, "WARN", "generator_warning", w, run_job_id=job["id"])

                            synth_df = gen_res.synthetic_df
                            if mode == "standalone" and requested_rows is not None:
                                assert len(synth_df) == int(requested_rows), (
                                    f"Output row count mismatch: expected {requested_rows}, got {len(synth_df)}"
                                )

                            if rep == 0:
                                sc_pct = int(round(scarcity * 100))
                                csv_name = (
                                    f"standalone_{gen}_{n_synth}rows_rep{rep}.csv"
                                    if mode == "standalone"
                                    else f"synth_s{sc_pct}_{gen}_r{ratio}_rep{rep}.csv"
                                )
                                meta_payload = {
                                    "candidate_id": gen_res.candidate_id,
                                    "mode": mode,
                                    "source_dataset_version_id": version["id"],
                                    "generator": gen,
                                    "model_family": gen_res.model_family,
                                    "configuration": cfg,
                                    "random_seed": rep_seed,
                                    "scarcity_level": scarcity,
                                    "synthetic_ratio": float(ratio or 1.0),
                                    "requested_rows": requested_rows,
                                    "generated_rows": int(len(synth_df)),
                                    "duration_seconds": gen_res.duration_seconds,
                                    "feature_schema": gen_res.feature_schema,
                                    "target_label_map": target_label_map,
                                    "created_at": utc_now(),
                                    "evaluation_run_id": run_id,
                                    "provenance": "SYNTHETIC",
                                    "export_policy": "evaluation_consistent_dev_fit",
                                    "privacy_note": "Empirical diagnostics only; not anonymous or differentially private.",
                                }
                                self._save_artifact_file(
                                    run_id,
                                    job["id"],
                                    "synthetic_csv",
                                    csv_name,
                                    synth_df.to_csv(index=False).encode("utf-8"),
                                    "text/csv",
                                    meta_payload,
                                )
                                self._save_artifact_file(
                                    run_id,
                                    job["id"],
                                    "metadata_sidecar",
                                    csv_name.replace(".csv", ".meta.json"),
                                    json.dumps(meta_payload, indent=2).encode("utf-8"),
                                    "application/json",
                                    meta_payload,
                                )

                            fid = evaluate_statistical_fidelity(
                                real_train, synth_df, target_col, include_feature_details=True
                            )
                            priv = evaluate_quality_and_privacy(real_train, val_clean, synth_df, target_col)
                            synth_cache[cache_key] = {
                                "synth_df": synth_df,
                                "fidelity": fid,
                                "privacy": priv,
                                "duration": gen_res.duration_seconds,
                                "candidate_id": gen_res.candidate_id,
                            }

                        cached = synth_cache[cache_key]
                        synth_df = cached["synth_df"]

                        if has_target and target_col is not None and clf_name != "none":
                            # Mode A: Real + Synthetic | Mode B (Standalone TSTR): Synthetic-only
                            train_input = (
                                synth_df
                                if mode == "standalone"
                                else pd.concat([real_train, synth_df], ignore_index=True)
                            )
                            self.repo.update_job_status(job["id"], "RUNNING", "fitting_classifier")
                            pipe = build_classifier(clf_name, train_input, target_col, rep_seed)
                            metrics = evaluate_classifier(pipe, train_input, val_clean, target_col)
                            cm = self._safe_confusion(pipe, val_clean, target_col)
                            self._persist_utility_metrics(
                                run_id,
                                job["id"],
                                "validation",
                                metrics,
                                cm,
                                0 if mode == "standalone" else len(real_train),
                                len(synth_df),
                            )
                            if rep == 0:
                                self._persist_shap(run_id, job["id"], pipe, train_input, val_clean, target_col, clf_name)

                        self.repo.insert_diagnostic_results(
                            [
                                {
                                    "run_id": run_id,
                                    "run_job_id": job["id"],
                                    "dimension": "fidelity",
                                    "diagnostic_name": "statistical_fidelity",
                                    "value": cached["fidelity"],
                                    "interpretation": {"reference_split": "validation_fold", "lower_distance_is_closer": True},
                                },
                                {
                                    "run_id": run_id,
                                    "run_job_id": job["id"],
                                    "dimension": "quality",
                                    "diagnostic_name": "data_quality",
                                    "value": {
                                        "total_synth_records": cached["privacy"].get("total_synth_records"),
                                        "valid_record_count": cached["privacy"].get("valid_record_count"),
                                        "invalid_record_count": cached["privacy"].get("invalid_record_count"),
                                        "invalid_record_rate": cached["privacy"].get("invalid_record_rate"),
                                        "synth_internal_dup_rate": cached["privacy"].get("synth_internal_dup_rate"),
                                        "real_train_internal_dup_rate": cached["privacy"].get("real_train_internal_dup_rate"),
                                    },
                                },
                                {
                                    "run_id": run_id,
                                    "run_job_id": job["id"],
                                    "dimension": "privacy",
                                    "diagnostic_name": "privacy_risk_dcr",
                                    "value": cached["privacy"],
                                    "interpretation": {
                                        "reference_split": "validation_fold",
                                        "limitation": "Empirical DCR and exact-match checks are not a formal privacy guarantee.",
                                    },
                                },
                            ]
                        )
                        self.repo.update_job_status(job["id"], "COMPLETED", "completed", completed=True)
                except Exception as job_exc:
                    safe_msg = str(job_exc)[:300]
                    self.repo.update_job_status(
                        job["id"],
                        "FAILED",
                        "failed",
                        error_code="JOB_EXECUTION_ERROR",
                        error_details_safe=safe_msg,
                        completed=True,
                    )
                    self.repo.add_run_event(
                        run_id, "WARN", "job_failed", f"Job {job['id']} failed: {safe_msg}", run_job_id=job["id"]
                    )

            if self._is_cancelled(run_id):
                self.repo.update_run_status(run_id, "CANCELLED", "cancelled", completed=True)
                self.repo.add_run_event(run_id, "WARN", "cancelled", "Run cancelled by user.")
                return

            # Deterministic candidate selection on validation results ONLY
            all_jobs = self.repo.list_run_jobs(run_id)
            all_metrics = self.repo.list_metric_results(run_id)
            all_diags = self.repo.list_diagnostic_results(run_id)
            sel = select_candidates(
                run=run,
                jobs=all_jobs,
                metrics=all_metrics,
                diagnostics=all_diags,
                mode=mode,
                has_target=has_target,
                primary_metric=cfg.get("primary_metric", "f1"),
                preferred_classifier=cfg.get("preferred_classifier"),
            )
            self.repo.save_candidate_selection(
                run_id=run_id,
                mode=mode,
                selection_policy=sel["selection_policy"],
                selected_candidate=sel["selected_candidate"],
                per_classifier=sel["per_classifier"],
                rankings=sel["rankings"],
                explanation=sel["explanation"],
                evaluation_version=sel["evaluation_version"],
            )
            self.repo.add_run_event(run_id, "INFO", "candidate_selection", sel["explanation"])

            # Frozen final evaluation on the 20% sealed test set (never used for selection)
            selected = sel.get("selected_candidate")
            if has_target and target_col is not None and selected is not None:
                self.repo.update_run_status(run_id, "RUNNING", "final_evaluation")
                try:
                    sc = float(selected["scarcity_level"])
                    gen = str(selected["generator"])
                    rat = float(selected["synthetic_ratio"])
                    clf = str(selected["classifier"])
                    rep0_key = (0, sc, gen, rat)
                    if (0, sc) in split_cache and rep0_key in synth_cache:
                        real_tr, _ = split_cache[(0, sc)]
                        _, sealed_clean = impute_and_clip_for_generation(real_tr, sealed_test_df, target_col)
                        synth_df = synth_cache[rep0_key]["synth_df"]

                        # Real-only baseline on sealed test
                        base_job_id = next(
                            (j["id"] for j in all_jobs if j["generator_name"] is None and j["classifier_name"] == clf and float(j["scarcity_level"]) == sc and j["status"] == "COMPLETED"),
                            None,
                        )
                        if base_job_id:
                            b_pipe = build_classifier(clf, real_tr, target_col, master_seed)
                            b_metrics = evaluate_classifier(b_pipe, real_tr, sealed_clean, target_col)
                            b_cm = self._safe_confusion(b_pipe, sealed_clean, target_col)
                            self._persist_utility_metrics(run_id, base_job_id, "final_test", b_metrics, b_cm, len(real_tr), 0)

                        # Selected candidate on sealed test
                        cand_job_id = (selected.get("supporting_job_ids") or [None])[0]
                        if cand_job_id:
                            train_input = synth_df if mode == "standalone" else pd.concat([real_tr, synth_df], ignore_index=True)
                            c_pipe = build_classifier(clf, train_input, target_col, master_seed)
                            c_metrics = evaluate_classifier(c_pipe, train_input, sealed_clean, target_col)
                            c_cm = self._safe_confusion(c_pipe, sealed_clean, target_col)
                            self._persist_utility_metrics(
                                run_id,
                                cand_job_id,
                                "final_test",
                                c_metrics,
                                c_cm,
                                0 if mode == "standalone" else len(real_tr),
                                len(synth_df),
                            )
                            self.repo.add_run_event(
                                run_id,
                                "INFO",
                                "final_evaluation",
                                f"Frozen final-test evaluation on {len(sealed_clean)} held-out rows completed for {gen} ({clf}).",
                            )
                except Exception as eval_exc:
                    self.repo.add_run_event(
                        run_id,
                        "WARN",
                        "final_evaluation",
                        f"Final held-out test evaluation skipped: {str(eval_exc)[:200]}",
                    )

            final_jobs = self.repo.list_run_jobs(run_id)
            n_failed = sum(1 for j in final_jobs if j["status"] == "FAILED")
            n_done = sum(1 for j in final_jobs if j["status"] == "COMPLETED")
            if n_done == 0 and n_failed > 0:
                self.repo.update_run_status(
                    run_id, "FAILED", "failed", f"All {n_failed} job(s) failed.", completed=True
                )
            else:
                self.repo.update_run_status(run_id, "COMPLETED", "completed", completed=True)
                self.repo.add_run_event(
                    run_id, "INFO", "completed", f"Run completed: {n_done} succeeded, {n_failed} failed."
                )
        except Exception as exc:
            self.repo.update_run_status(run_id, "FAILED", "failed", str(exc)[:300], completed=True)
            self.repo.add_run_event(run_id, "ERROR", "failed", f"Run aborted: {str(exc)[:300]}")

    @staticmethod
    def _safe_confusion(pipe: Any, val_df: pd.DataFrame, target_col: str) -> dict[str, int]:
        try:
            y_true = val_df[target_col].astype(int).to_numpy()
            y_pred = pipe.predict(val_df.drop(columns=[target_col]))
            labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
            if len(labels) == 2:
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
                return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
            return {"matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
        except Exception:
            return {}

    def _persist_utility_metrics(
        self,
        run_id: str,
        job_id: str,
        split_name: str,
        metrics: dict[str, float],
        cm: dict[str, Any],
        n_real: int,
        n_synth: int,
    ) -> None:
        rows = []
        for k, v in metrics.items():
            val = None if np.isnan(v) else float(v)
            rows.append(
                {
                    "run_id": run_id,
                    "run_job_id": job_id,
                    "evaluation_split": split_name,
                    "metric_name": k,
                    "metric_value": val,
                    "support": {"n_real": n_real, "n_synth": n_synth, "confusion_matrix": cm},
                }
            )
        self.repo.insert_metric_results(rows)

    def _persist_shap(
        self,
        run_id: str,
        job_id: str,
        pipe: Any,
        bg_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target_col: str,
        clf_name: str,
    ) -> None:
        try:
            imp_df = compute_shap_importance(pipe, bg_df, val_df, target_col, clf_name, max_samples=100)
            self.repo.insert_diagnostic_results(
                [
                    {
                        "run_id": run_id,
                        "run_job_id": job_id,
                        "dimension": "explainability",
                        "diagnostic_name": "shap_global_importance",
                        "value": {
                            "explainer_type": "LinearExplainer" if clf_name == "logistic_regression" else "TreeExplainer",
                            "classifier": clf_name,
                            "top_features": imp_df.head(12).to_dict(orient="records"),
                        },
                        "interpretation": {
                            "note": "SHAP values describe model feature attribution, not causality, validity, fairness, or privacy."
                        },
                    }
                ]
            )
        except Exception:
            pass
