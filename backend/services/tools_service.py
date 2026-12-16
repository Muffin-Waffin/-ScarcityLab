"""Typed, project-scoped backend tools for the ScarcityLab Research Orchestrator."""

from typing import Any

from backend.persistence.repository import Repository
from backend.services.dataset_service import DatasetService
from backend.services.experiment_service import ExperimentService
from backend.services.recommendation_service import compute_uncertainty, evaluate_recommendations
from backend.services.report_service import ReportService
from backend.workers.experiment_worker import ExperimentWorker


class ToolAccessError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ResearchTools:
    """Authoritative, deterministic tool suite enforced with project ownership & approval gates."""

    def __init__(
        self,
        repo: Repository,
        ds_svc: DatasetService,
        exp_svc: ExperimentService,
        worker: ExperimentWorker,
        rep_svc: ReportService,
    ) -> None:
        self.repo = repo
        self.ds_svc = ds_svc
        self.exp_svc = exp_svc
        self.worker = worker
        self.rep_svc = rep_svc

    def _assert_version_owner(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self.repo.get_dataset_version(version_id)
        if not ver:
            raise ToolAccessError("VERSION_NOT_FOUND", "Dataset version not found.")
        ds = self.repo.get_dataset(ver["dataset_id"])
        if not ds or ds["project_id"] != project_id:
            raise ToolAccessError("UNAUTHORIZED_PROJECT_ACCESS", "Dataset version does not belong to the active project.")
        return ver

    def _assert_experiment_owner(self, project_id: str, experiment_id: str) -> dict[str, Any]:
        exp = self.repo.get_experiment(experiment_id)
        if not exp or exp["project_id"] != project_id:
            raise ToolAccessError("UNAUTHORIZED_PROJECT_ACCESS", "Experiment does not belong to the active project.")
        return exp

    def _assert_run_owner(self, project_id: str, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        run = self.repo.get_run(run_id)
        if not run:
            raise ToolAccessError("RUN_NOT_FOUND", "Experiment run not found.")
        exp = self._assert_experiment_owner(project_id, run["experiment_id"])
        return run, exp

    def profile_dataset(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        ds = self.repo.get_dataset(ver["dataset_id"])
        return {
            "dataset": ds,
            "version_id": ver["id"],
            "version_number": ver["version_number"],
            "row_count": ver["row_count"],
            "column_count": ver["column_count"],
            "overview": ver["profile"]["overview"],
            "quality": ver["profile"]["quality"],
            "pii_scan": ver["pii_scan"],
        }

    def inspect_dataset_schema(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        return {
            "version_id": ver["id"],
            "inferred_schema": ver["inferred_schema"],
            "confirmed_schema": ver["confirmed_schema"],
        }

    def inspect_feature_distribution(self, project_id: str, version_id: str, feature_name: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        dists = ver["profile"]["distributions"]
        for nd in dists.get("numeric", []):
            if nd["column"] == feature_name:
                return {"type": "numeric", "distribution": nd}
        for cd in dists.get("categorical", []):
            if cd["column"] == feature_name:
                return {"type": "categorical", "distribution": cd}
        raise ToolAccessError("FEATURE_NOT_FOUND", f"No distribution profile for feature '{feature_name}'.")

    def scan_dataset_for_pii(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        return {"version_id": ver["id"], "pii_scan": ver["pii_scan"], "pii_actions": ver["pii_actions"]}

    def analyse_class_balance(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        ov = ver["profile"]["overview"]
        td = ov.get("target_distribution") or {}
        counts = td.get("counts", {})
        total = sum(int(v) for v in counts.values()) if counts else ver["row_count"]
        min_count = min((int(v) for v in counts.values()), default=0)
        max_count = max((int(v) for v in counts.values()), default=0)
        ratio = round(min_count / max_count, 4) if max_count > 0 else 0.0
        return {
            "version_id": ver["id"],
            "target_column": td.get("column"),
            "counts": counts,
            "total_rows": total,
            "minority_to_majority_ratio": ratio,
            "is_imbalanced": bool(counts and ratio < 0.4),
            "binary_candidates": ov.get("binary_candidates", []),
        }

    def inspect_missing_values(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        qual = ver["profile"]["quality"]
        return {
            "version_id": ver["id"],
            "row_count": ver["row_count"],
            "missing_cells": qual.get("missing_cells", 0),
            "missing_rate": qual.get("missing_rate", 0.0),
            "columns_with_missing": qual.get("columns_with_missing", {}),
        }

    def inspect_duplicates(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        qual = ver["profile"]["quality"]
        return {
            "version_id": ver["id"],
            "row_count": ver["row_count"],
            "duplicate_rows": qual.get("duplicate_rows", 0),
            "duplicate_rate": qual.get("duplicate_rate", 0.0),
        }

    def inspect_data_quality(self, project_id: str, version_id: str) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        ov = ver["profile"]["overview"]
        return {
            "version_id": ver["id"],
            "row_count": ver["row_count"],
            "column_count": ver["column_count"],
            "feature_count": ov.get("feature_count"),
            "identifier_columns": ov.get("identifier_columns", []),
            "composite_columns": ov.get("composite_columns", []),
            "quality": ver["profile"]["quality"],
            "pii_findings_count": len((ver.get("pii_scan") or {}).get("flagged_columns", [])),
        }

    def assess_experiment_suitability(self, project_id: str, version_id: str, target_column: str | None = None) -> dict[str, Any]:
        ver = self._assert_version_owner(project_id, version_id)
        ov = ver["profile"]["overview"]
        td = ov.get("target_distribution") or {}
        target = target_column or td.get("column") or (ov.get("binary_candidates") or [None])[0]
        findings: list[str] = []
        id_cols = ov.get("identifier_columns", [])
        if id_cols:
            findings.append(f"Identifier column(s) detected ({', '.join(id_cols)}) — must be excluded from model training and synthesis to prevent target/memorisation leakage.")
        comp_cols = ov.get("composite_columns", [])
        for cc in comp_cols:
            findings.append(cc["recommendation"])
        imb = td.get("imbalance_ratio")
        if imb is not None and float(imb) < 1.35:
            findings.append(
                f"Target '{target}' is nearly balanced (imbalance ratio {imb}:1). This can still test scarcity, "
                "but may not demonstrate minority-class augmentation gains as clearly as an imbalanced benchmark."
            )
        if ver["row_count"] < 150:
            findings.append(f"Small total dataset ({ver['row_count']} rows): 10% scarcity folds may have very few minority examples.")
        return {
            "version_id": ver["id"],
            "target_column": target,
            "total_columns": ov.get("column_count"),
            "feature_count": ov.get("feature_count"),
            "numeric_feature_columns": ov.get("numeric_feature_columns", []),
            "categorical_feature_columns": ov.get("categorical_feature_columns", []),
            "identifier_columns": id_cols,
            "composite_columns": comp_cols,
            "imbalance_ratio": imb,
            "suitability_findings": findings,
            "approved_scarcity_default": [0.1, 0.25, 0.5, 0.75],
        }

    def estimate_experiment_cost(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        res = self.validate_experiment_configuration(project_id, payload)
        matrix = res["execution_matrix"]
        gens = res["configuration"].get("generators", [])
        heavy = any(g in ("ctgan", "tvae") for g in gens)
        return {
            "execution_matrix": matrix,
            "warnings": res["warnings"],
            "estimated_tier": "heavy_neural" if heavy else "fast_statistical",
            "requires_approval": True,
        }

    def compare_experiment_configurations(self, project_id: str, experiment_id_a: str, experiment_id_b: str) -> dict[str, Any]:
        exp_a = self._assert_experiment_owner(project_id, experiment_id_a)
        exp_b = self._assert_experiment_owner(project_id, experiment_id_b)
        cfg_a, cfg_b = exp_a["configuration"], exp_b["configuration"]
        diffs = {}
        for key in sorted(set(cfg_a.keys()) | set(cfg_b.keys())):
            if cfg_a.get(key) != cfg_b.get(key):
                diffs[key] = {"experiment_a": cfg_a.get(key), "experiment_b": cfg_b.get(key)}
        return {"experiment_a": exp_a["id"], "experiment_b": exp_b["id"], "differences": diffs}

    def validate_experiment_configuration(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        ver_id = str(payload.get("dataset_version_id", ""))
        self._assert_version_owner(project_id, ver_id)
        return self.exp_svc.validate_config({**payload, "project_id": project_id})

    def create_experiment(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        ver_id = str(payload.get("dataset_version_id", ""))
        self._assert_version_owner(project_id, ver_id)
        return self.exp_svc.create_validated_experiment({**payload, "project_id": project_id})

    def start_experiment(self, project_id: str, experiment_id: str, approval_id: str | None) -> dict[str, Any]:
        self._assert_experiment_owner(project_id, experiment_id)
        if not approval_id:
            raise ToolAccessError("APPROVAL_REQUIRED", "Explicit user approval is required before launching an experiment.")
        appr = self.repo.get_approval_event(approval_id)
        if not appr or appr["status"] != "APPROVED" or appr.get("experiment_id") != experiment_id:
            raise ToolAccessError("APPROVAL_REQUIRED", "A valid APPROVED approval record is required to launch.")
        return self.worker.launch_run(experiment_id)

    def get_experiment_status(self, project_id: str, run_id: str) -> dict[str, Any]:
        run, exp = self._assert_run_owner(project_id, run_id)
        jobs = self.repo.list_run_jobs(run_id)
        return {
            "run": run,
            "experiment": exp,
            "counts": {
                "total": len(jobs),
                "completed": sum(1 for j in jobs if j["status"] == "COMPLETED"),
                "running": sum(1 for j in jobs if j["status"] == "RUNNING"),
                "queued": sum(1 for j in jobs if j["status"] == "QUEUED"),
                "failed": sum(1 for j in jobs if j["status"] == "FAILED"),
                "cancelled": sum(1 for j in jobs if j["status"] == "CANCELLED"),
            },
        }

    def get_experiment_logs(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        self._assert_run_owner(project_id, run_id)
        return self.repo.list_run_events(run_id)

    def cancel_experiment(self, project_id: str, run_id: str) -> dict[str, Any]:
        self._assert_run_owner(project_id, run_id)
        self.repo.request_cancel_run(run_id)
        self.repo.add_run_event(run_id, "WARN", "cancel_requested", "Cancellation requested via research orchestrator.")
        return self.repo.get_run(run_id)  # type: ignore[return-value]

    def get_experiment_results(self, project_id: str, run_id: str) -> dict[str, Any]:
        run, exp = self._assert_run_owner(project_id, run_id)
        jobs = self.repo.list_run_jobs(run_id)
        metrics = self.repo.list_metric_results(run_id)
        diagnostics = self.repo.list_diagnostic_results(run_id)
        artifacts = self.repo.list_artifacts(run_id)
        primary_metric = exp["configuration"].get("primary_metric", "f1")
        mode = exp["configuration"].get("mode") or exp.get("mode") or "augmentation"
        has_target = bool(exp["configuration"].get("has_target", bool(exp.get("target_column"))))
        rec = evaluate_recommendations(
            run, jobs, metrics, diagnostics, primary_metric=primary_metric, mode=mode, has_target=has_target
        )
        selection = self.repo.get_candidate_selection(run_id)

        # Aggregate curve points
        m_by_job: dict[str, dict[str, Any]] = {}
        for m in metrics:
            m_by_job.setdefault(m["run_job_id"], {})[m["metric_name"]] = m["metric_value"]

        curve_groups: dict[tuple[float, str, float, str], list[dict[str, Any]]] = {}
        for j in jobs:
            if j["status"] != "COMPLETED":
                continue
            jm = m_by_job.get(j["id"], {})
            key = (float(j["scarcity_level"]), str(j["generator_name"] or "real_only"), float(j["synthetic_ratio"] or 0.0), str(j["classifier_name"]))
            curve_groups.setdefault(key, []).append(jm)

        aggregated = []
        for (sc, gen, rat, clf), items in curve_groups.items():
            row: dict[str, Any] = {"scarcity_level": sc, "generator": gen, "synthetic_ratio": rat, "classifier": clf, "n_runs": len(items)}
            for mn in ("f1", "pr_auc", "roc_auc", "accuracy", "precision", "recall"):
                vals = [float(x[mn]) for x in items if x.get(mn) is not None]
                row[mn] = compute_uncertainty(vals)
            aggregated.append(row)

        return {
            "run": run,
            "experiment": exp,
            "mode": mode,
            "has_target": has_target,
            "recommendation": rec,
            "selection": selection,
            "aggregated_curves": aggregated,
            "diagnostics": diagnostics,
            "artifacts": artifacts,
        }

    def select_candidate(self, project_id: str, run_id: str) -> dict[str, Any]:
        res = self.get_experiment_results(project_id, run_id)
        return res.get("selection") or {
            "selected_candidate": res["recommendation"].get("recommended_strategy"),
            "rankings": res["recommendation"].get("all_strategies", []),
            "explanation": res["recommendation"].get("conclusion_narrative", ""),
        }

    def compare_candidates(self, project_id: str, run_id: str) -> dict[str, Any]:
        res = self.get_experiment_results(project_id, run_id)
        sel = res.get("selection") or {}
        return {
            "run_id": run_id,
            "mode": res.get("mode", "augmentation"),
            "selection_policy": sel.get("selection_policy") or res["recommendation"].get("selection_policy"),
            "rankings": sel.get("rankings") or res["recommendation"].get("all_strategies", []),
        }

    def compare_experiments(self, project_id: str, run_ids: list[str]) -> list[dict[str, Any]]:
        comparisons = []
        for rid in run_ids:
            res = self.get_experiment_results(project_id, rid)
            comparisons.append(
                {
                    "run_id": rid,
                    "experiment_name": res["experiment"]["name"],
                    "is_demo": res["run"]["is_demo"],
                    "utility_verdict": res["recommendation"]["utility_verdict"],
                    "recommended_strategy": res["recommendation"]["recommended_strategy"],
                }
            )
        return comparisons

    def get_synthetic_dataset_preview(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        self._assert_run_owner(project_id, run_id)
        return [a for a in self.repo.list_artifacts(run_id) if a["artifact_type"] in ("synthetic_csv", "metadata_sidecar")]

    def get_fidelity_metrics(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        self._assert_run_owner(project_id, run_id)
        return self.repo.list_diagnostic_results(run_id, dimension="fidelity")

    def get_privacy_diagnostics(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        self._assert_run_owner(project_id, run_id)
        return self.repo.list_diagnostic_results(run_id, dimension="privacy")

    def get_shap_analysis(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        self._assert_run_owner(project_id, run_id)
        return self.repo.list_diagnostic_results(run_id, dimension="explainability")

    def generate_experiment_report(self, project_id: str, run_id: str) -> dict[str, Any]:
        self._assert_run_owner(project_id, run_id)
        return self.rep_svc.generate_html_report(run_id)

    def export_synthetic_dataset(self, project_id: str, run_id: str, artifact_id: str) -> dict[str, Any]:
        self._assert_run_owner(project_id, run_id)
        art = self.repo.get_artifact(artifact_id)
        if not art or art["run_id"] != run_id:
            raise ToolAccessError("ARTIFACT_NOT_FOUND", "Artifact not found for this run.")
        return {"artifact": art, "download_url": f"/api/artifacts/{art['id']}/download"}

    def retry_failed_experiment(self, project_id: str, run_id: str) -> dict[str, Any]:
        self._assert_run_owner(project_id, run_id)
        run = self.worker.retry_failed(run_id)
        if not run:
            raise ToolAccessError("RUN_NOT_FOUND", "Experiment run not found.")
        return run

    def analyse_utility(self, project_id: str, run_id: str) -> dict[str, Any]:
        res = self.get_experiment_results(project_id, run_id)
        rec = res["recommendation"]
        return {
            "run_id": run_id,
            "utility_verdict": rec["utility_verdict"],
            "recommended_strategy": rec.get("recommended_strategy"),
            "all_strategies": rec.get("all_strategies", []),
            "utility_reasons": rec.get("utility_reasons", []),
        }

    def analyse_fidelity(self, project_id: str, run_id: str) -> dict[str, Any]:
        diags = self.get_fidelity_metrics(project_id, run_id)
        return {
            "run_id": run_id,
            "count": len(diags),
            "sample": diags[:12],
        }

    def analyse_privacy(self, project_id: str, run_id: str) -> dict[str, Any]:
        diags = self.get_privacy_diagnostics(project_id, run_id)
        return {
            "run_id": run_id,
            "count": len(diags),
            "limitation": "Empirical exact-match and nearest-neighbour DCR checks are diagnostic signals only, not formal differential privacy guarantees.",
            "sample": diags[:12],
        }

    def generate_followup_experiment(self, project_id: str, run_id: str) -> dict[str, Any]:
        res = self.get_experiment_results(project_id, run_id)
        exp = res["experiment"]
        cfg = dict(exp["configuration"])
        rec = res["recommendation"]
        # Propose targeted follow-up: increase repetitions if n=1 or test minority balancing if not already used
        next_reps = max(3, int(cfg.get("repetitions", 2))) if any(s.get("n_runs", 1) < 3 for s in rec.get("all_strategies", [])) else int(cfg.get("repetitions", 2))
        next_balance = "minority_50_50" if cfg.get("balancing_mode") == "preserve" else "preserve"
        followup_payload = {
            "dataset_version_id": exp["dataset_version_id"],
            "name": f"Follow-up: {exp['name']}",
            "target_column": exp["target_column"],
            "positive_class": exp["positive_class"],
            "scarcity_levels": cfg.get("scarcity_levels", [0.1, 0.25]),
            "generators": cfg.get("generators", ["gaussian_copula", "smote"]),
            "synthetic_ratios": cfg.get("synthetic_ratios", [1.0]),
            "classifiers": cfg.get("classifiers", ["logistic_regression", "random_forest"]),
            "repetitions": next_reps,
            "balancing_mode": next_balance,
            "epochs": cfg.get("epochs", 30),
            "primary_metric": cfg.get("primary_metric", "f1"),
            "master_seed": int(cfg.get("master_seed", 42)) + 100,
        }
        return self.create_experiment(project_id, followup_payload)
