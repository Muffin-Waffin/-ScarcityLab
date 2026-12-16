"""Pydantic-validated LangChain StructuredTools for ScarcityLab's LangGraph Research Agent."""

import json
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from backend.persistence.repository import Repository
from backend.services.experiment_service import ExperimentValidationError
from backend.services.tools_service import ResearchTools, ToolAccessError


class VersionIdInput(BaseModel):
    version_id: str = Field(..., description="Dataset version ID to inspect.")


class FeatureDistInput(BaseModel):
    version_id: str = Field(..., description="Dataset version ID.")
    feature_name: str = Field(..., description="Exact column name to inspect.")


class SuitabilityInput(BaseModel):
    version_id: str = Field(..., description="Dataset version ID.")
    target_column: str | None = Field(default=None, description="Optional target column to evaluate.")


class ExperimentDraftInput(BaseModel):
    dataset_version_id: str = Field(..., description="Dataset version ID.")
    name: str = Field(..., description="Descriptive experiment name.")
    mode: Literal["augmentation", "standalone"] = Field(default="augmentation", description="Operating mode: 'augmentation' (Augmentation Lab) or 'standalone' (Standalone Studio).")
    target_column: str | None = Field(default=None, description="Classification target column name (optional for targetless Standalone Studio).")
    positive_class: str | None = Field(default=None, description="Explicit positive class label (optional).")
    requested_rows: int | None = Field(default=None, ge=10, le=500000, description="Exact synthetic row count for Standalone Studio.")
    scarcity_levels: list[float] = Field(
        default=[0.1, 0.25, 0.5, 0.75],
        description="Approved academic default is [0.1, 0.25, 0.5, 0.75] training-data availability.",
    )
    generators: list[str] = Field(
        default=["gaussian_copula", "smote"],
        description="Synthesizers (gaussian_copula, ctgan, tvae) and conventional oversampling baseline (smote).",
    )
    synthetic_ratios: list[float] = Field(default=[1.0], description="Synthetic-to-real ratios e.g. [0.5, 1.0, 2.0].")
    classifiers: list[str] = Field(default=["logistic_regression", "random_forest"], description="Classifiers: logistic_regression, random_forest, xgboost.")
    repetitions: int = Field(default=2, ge=1, le=10, description="Number of repeated random-seed folds.")
    balancing_mode: Literal["preserve", "minority_50_50"] = Field(default="preserve")
    epochs: int = Field(default=30, ge=5, le=300)
    primary_metric: Literal["f1", "pr_auc", "roc_auc"] = Field(default="f1")


class CompareConfigsInput(BaseModel):
    experiment_id_a: str = Field(..., description="First experiment ID.")
    experiment_id_b: str = Field(..., description="Second experiment ID.")


class RunIdInput(BaseModel):
    run_id: str = Field(..., description="Experiment run ID.")


class CompareRunsInput(BaseModel):
    run_ids: list[str] = Field(..., min_length=1, description="List of run IDs to compare.")


class ExportSyntheticInput(BaseModel):
    run_id: str = Field(..., description="Experiment run ID.")
    artifact_id: str = Field(..., description="Artifact ID of synthetic CSV.")


class StartExperimentInput(BaseModel):
    experiment_id: str = Field(..., description="Experiment ID to start (requires prior user approval).")


def build_agent_tools(
    repo: Repository,
    tools_svc: ResearchTools,
    project_id: str,
    conversation_id: str,
    collected_artifacts: list[dict[str, Any]],
    collected_tool_calls: list[dict[str, Any]],
    status_cb: Callable[[str], None] | None = None,
) -> tuple[list[Any], dict[str, dict[str, Any]]]:
    """Return (StructuredTools, pending_approval_holder) bound to project_id and conversation_id."""
    from langchain_core.tools import StructuredTool

    pending_approval_holder: dict[str, Any] = {}

    def _emit(msg: str) -> None:
        if status_cb:
            status_cb(msg)

    def _safe_call(tool_name: str, fn: Callable[[], Any]) -> str:
        try:
            res = fn()
            collected_tool_calls.append({"tool": tool_name})
            return json.dumps(res, default=str)
        except (ToolAccessError, ExperimentValidationError) as exc:
            code = getattr(exc, "code", "VALIDATION_ERROR")
            msg = getattr(exc, "message", str(exc))
            return json.dumps({"error": code, "message": msg})
        except Exception as exc:
            return json.dumps({"error": "TOOL_ERROR", "message": str(exc)})

    # --- Layer B: Dataset Intelligence Tools (Read-only) ---
    def profile_dataset(version_id: str) -> str:
        _emit("Profiling dataset...")
        def _run():
            res = tools_svc.profile_dataset(project_id, version_id)
            collected_artifacts.append({
                "type": "dataset_profile",
                "dataset_id": res["dataset"]["id"],
                "version_id": version_id,
                "title": f"Dataset Profile: {res['dataset']['name']} (v{res['version_number']})",
            })
            return {
                "row_count": res["row_count"],
                "column_count": res["column_count"],
                "overview": res["overview"],
                "quality": res["quality"],
                "pii_scan": res["pii_scan"],
            }
        return _safe_call("profile_dataset", _run)

    def inspect_dataset_schema(version_id: str) -> str:
        _emit("Inspecting dataset schema...")
        return _safe_call("inspect_dataset_schema", lambda: tools_svc.inspect_dataset_schema(project_id, version_id))

    def inspect_feature_distribution(version_id: str, feature_name: str) -> str:
        _emit(f"Inspecting distribution of {feature_name}...")
        return _safe_call("inspect_feature_distribution", lambda: tools_svc.inspect_feature_distribution(project_id, version_id, feature_name))

    def analyse_class_balance(version_id: str) -> str:
        _emit("Analysing class distribution...")
        return _safe_call("analyse_class_balance", lambda: tools_svc.analyse_class_balance(project_id, version_id))

    def inspect_missing_values(version_id: str) -> str:
        _emit("Inspecting missing values...")
        return _safe_call("inspect_missing_values", lambda: tools_svc.inspect_missing_values(project_id, version_id))

    def inspect_duplicates(version_id: str) -> str:
        _emit("Inspecting duplicate records...")
        return _safe_call("inspect_duplicates", lambda: tools_svc.inspect_duplicates(project_id, version_id))

    def scan_dataset_for_pii(version_id: str) -> str:
        _emit("Scanning dataset for PII...")
        return _safe_call("scan_dataset_for_pii", lambda: tools_svc.scan_dataset_for_pii(project_id, version_id))

    def inspect_data_quality(version_id: str) -> str:
        _emit("Evaluating data quality...")
        return _safe_call("inspect_data_quality", lambda: tools_svc.inspect_data_quality(project_id, version_id))

    def assess_experiment_suitability(version_id: str, target_column: str | None = None) -> str:
        _emit("Assessing feature & target suitability...")
        return _safe_call(
            "assess_experiment_suitability",
            lambda: tools_svc.assess_experiment_suitability(project_id, version_id, target_column),
        )

    # --- Layer C: Experiment Planning Tools (Planning) ---
    def _create_draft_common(tool_name: str, payload: dict[str, Any]) -> str:
        _emit("Preparing experimental configuration...")
        def _run():
            created = tools_svc.create_experiment(project_id, {**payload, "master_seed": 42})
            exp = created["experiment"]
            matrix = created["execution_matrix"]
            appr = repo.create_approval_event(
                conversation_id=conversation_id,
                action_type="launch_experiment",
                experiment_id=exp["id"],
                payload={"execution_matrix": matrix},
            )
            repo.update_conversation(conversation_id, active_experiment_id=exp["id"])
            pending_approval_holder["approval"] = {
                "approval_id": appr["id"],
                "experiment_id": exp["id"],
                "action_type": "launch_experiment",
                "execution_matrix": matrix,
            }
            collected_artifacts.append({
                "type": "experiment_config",
                "experiment_id": exp["id"],
                "approval_id": appr["id"],
                "status": "PENDING",
                "execution_matrix": matrix,
                "warnings": created["warnings"],
            })
            return {
                "experiment_id": exp["id"],
                "approval_id": appr["id"],
                "approval_status": "PENDING_USER_APPROVAL",
                "execution_matrix": matrix,
                "warnings": created["warnings"],
            }
        return _safe_call(tool_name, _run)

    def create_experiment_draft(**kwargs: Any) -> str:
        return _create_draft_common("create_experiment_draft", kwargs)

    def validate_experiment_configuration(**kwargs: Any) -> str:
        _emit("Validating experiment configuration...")
        return _safe_call(
            "validate_experiment_configuration",
            lambda: tools_svc.validate_experiment_configuration(project_id, {**kwargs, "master_seed": 42}),
        )

    def estimate_experiment_cost(**kwargs: Any) -> str:
        _emit("Estimating experiment workload...")
        return _safe_call(
            "estimate_experiment_cost",
            lambda: tools_svc.estimate_experiment_cost(project_id, {**kwargs, "master_seed": 42}),
        )

    def compare_experiment_configurations(experiment_id_a: str, experiment_id_b: str) -> str:
        _emit("Comparing experiment configurations...")
        return _safe_call(
            "compare_experiment_configurations",
            lambda: tools_svc.compare_experiment_configurations(project_id, experiment_id_a, experiment_id_b),
        )

    # --- Layer D: Execution Tools ---
    def start_experiment(experiment_id: str) -> str:
        _emit("Requesting approval to start experiment...")
        def _run():
            exp = repo.get_experiment(experiment_id)
            if not exp or exp["project_id"] != project_id:
                raise ToolAccessError("UNAUTHORIZED_PROJECT_ACCESS", "Experiment does not belong to active project.")
            pending_approval_holder["approval"] = {
                "experiment_id": experiment_id,
                "action_type": "launch_experiment",
                "requires_interrupt": True,
            }
            return {
                "status": "APPROVAL_REQUIRED",
                "experiment_id": experiment_id,
                "message": "Waiting for user approval before launching ML execution.",
            }
        return _safe_call("start_experiment", _run)

    def get_experiment_status(run_id: str) -> str:
        _emit("Checking experiment run status...")
        def _run():
            res = tools_svc.get_experiment_status(project_id, run_id)
            collected_artifacts.append({"type": "execution_monitor", "run_id": run_id, "title": f"Execution: {run_id}"})
            return res
        return _safe_call("get_experiment_status", _run)

    def get_experiment_logs(run_id: str) -> str:
        _emit("Retrieving execution logs...")
        return _safe_call("get_experiment_logs", lambda: {"run_id": run_id, "events": tools_svc.get_experiment_logs(project_id, run_id)[-25:]})

    def cancel_experiment(run_id: str) -> str:
        _emit("Cancelling experiment run...")
        return _safe_call("cancel_experiment", lambda: tools_svc.cancel_experiment(project_id, run_id))

    def retry_failed_experiment(run_id: str) -> str:
        _emit("Retrying failed jobs...")
        return _safe_call("retry_failed_experiment", lambda: tools_svc.retry_failed_experiment(project_id, run_id))

    def get_experiment_results(run_id: str) -> str:
        _emit("Analysing experimental results...")
        def _run():
            res = tools_svc.get_experiment_results(project_id, run_id)
            collected_artifacts.append({"type": "scarcity_curve", "run_id": run_id, "title": "Data Scarcity Curve"})
            return {"is_demo": res["run"]["is_demo"], "recommendation": res["recommendation"]}
        return _safe_call("get_experiment_results", _run)

    # --- Layer E: Research Analysis Tools ---
    def compare_experiment_runs(run_ids: list[str]) -> str:
        _emit("Comparing experiment runs...")
        return _safe_call("compare_experiment_runs", lambda: tools_svc.compare_experiments(project_id, run_ids))

    def analyse_utility(run_id: str) -> str:
        _emit("Evaluating downstream predictive utility...")
        def _run():
            res = tools_svc.analyse_utility(project_id, run_id)
            collected_artifacts.append({"type": "scarcity_curve", "run_id": run_id, "title": "Data Scarcity Curve"})
            return res
        return _safe_call("analyse_utility", _run)

    def analyse_fidelity(run_id: str) -> str:
        _emit("Analysing statistical fidelity...")
        def _run():
            res = tools_svc.analyse_fidelity(project_id, run_id)
            collected_artifacts.append({"type": "fidelity_analysis", "run_id": run_id, "title": "Statistical Fidelity"})
            return res
        return _safe_call("analyse_fidelity", _run)

    def analyse_privacy(run_id: str) -> str:
        _emit("Analysing empirical privacy diagnostics...")
        def _run():
            res = tools_svc.analyse_privacy(project_id, run_id)
            collected_artifacts.append({"type": "privacy_diagnostics", "run_id": run_id, "title": "Privacy-Risk Diagnostics"})
            return res
        return _safe_call("analyse_privacy", _run)

    def compare_shap_importance(run_id: str) -> str:
        _emit("Comparing SHAP feature importances...")
        def _run():
            diags = tools_svc.get_shap_analysis(project_id, run_id)
            collected_artifacts.append({"type": "shap_analysis", "run_id": run_id, "title": "SHAP Explainability"})
            return {"run_id": run_id, "count": len(diags), "sample": diags[:6]}
        return _safe_call("compare_shap_importance", _run)

    def generate_followup_experiment(run_id: str) -> str:
        _emit("Designing targeted follow-up experiment...")
        def _run():
            created = tools_svc.generate_followup_experiment(project_id, run_id)
            exp = created["experiment"]
            matrix = created["execution_matrix"]
            appr = repo.create_approval_event(
                conversation_id=conversation_id,
                action_type="launch_experiment",
                experiment_id=exp["id"],
                payload={"execution_matrix": matrix},
            )
            pending_approval_holder["approval"] = {
                "approval_id": appr["id"],
                "experiment_id": exp["id"],
                "action_type": "launch_experiment",
                "execution_matrix": matrix,
            }
            collected_artifacts.append({
                "type": "experiment_config",
                "experiment_id": exp["id"],
                "approval_id": appr["id"],
                "status": "PENDING",
                "execution_matrix": matrix,
                "warnings": created["warnings"],
            })
            return {"experiment_id": exp["id"], "approval_id": appr["id"], "execution_matrix": matrix}
        return _safe_call("generate_followup_experiment", _run)

    def generate_research_report(run_id: str) -> str:
        _emit("Generating 15-section research report...")
        def _run():
            rep = tools_svc.generate_experiment_report(project_id, run_id)
            collected_artifacts.append({
                "type": "research_report",
                "report_id": rep["id"],
                "run_id": run_id,
                "title": rep["title"],
                "download_url": f"/api/reports/{rep['id']}/download",
            })
            return {"report_id": rep["id"], "download_url": f"/api/reports/{rep['id']}/download"}
        return _safe_call("generate_research_report", _run)

    def export_synthetic_dataset(run_id: str, artifact_id: str) -> str:
        _emit("Preparing synthetic dataset export...")
        return _safe_call("export_synthetic_dataset", lambda: tools_svc.export_synthetic_dataset(project_id, run_id, artifact_id))

    def select_candidate(run_id: str) -> str:
        _emit("Running deterministic candidate selection...")
        return _safe_call("select_candidate", lambda: tools_svc.select_candidate(project_id, run_id))

    def compare_candidates(run_id: str) -> str:
        _emit("Comparing candidate rankings...")
        return _safe_call("compare_candidates", lambda: tools_svc.compare_candidates(project_id, run_id))

    lc_tools = [
        StructuredTool.from_function(profile_dataset, name="profile_dataset", description="Profile a dataset version (overview, quality, PII).", args_schema=VersionIdInput),
        StructuredTool.from_function(inspect_dataset_schema, name="inspect_dataset_schema", description="Inspect inferred and confirmed column schema.", args_schema=VersionIdInput),
        StructuredTool.from_function(inspect_feature_distribution, name="inspect_feature_distribution", description="Inspect numeric or categorical distribution of one feature.", args_schema=FeatureDistInput),
        StructuredTool.from_function(analyse_class_balance, name="analyse_class_balance", description="Analyse target class counts and imbalance ratio.", args_schema=VersionIdInput),
        StructuredTool.from_function(inspect_missing_values, name="inspect_missing_values", description="Inspect missing value counts and per-column rates.", args_schema=VersionIdInput),
        StructuredTool.from_function(inspect_duplicates, name="inspect_duplicates", description="Inspect exact duplicate row count and rate.", args_schema=VersionIdInput),
        StructuredTool.from_function(scan_dataset_for_pii, name="scan_dataset_for_pii", description="Scan dataset columns for potential PII.", args_schema=VersionIdInput),
        StructuredTool.from_function(inspect_data_quality, name="inspect_data_quality", description="Inspect overall dataset quality summary.", args_schema=VersionIdInput),
        StructuredTool.from_function(assess_experiment_suitability, name="assess_experiment_suitability", description="Evaluate identifier leakage, composite features (e.g. Blood Pressure), target balance, and experiment suitability.", args_schema=SuitabilityInput),
        StructuredTool.from_function(create_experiment_draft, name="create_experiment_draft", description="Create and validate a controlled scarcity experiment draft awaiting user approval.", args_schema=ExperimentDraftInput),
        StructuredTool.from_function(validate_experiment_configuration, name="validate_experiment_configuration", description="Validate an experiment configuration without saving it.", args_schema=ExperimentDraftInput),
        StructuredTool.from_function(estimate_experiment_cost, name="estimate_experiment_cost", description="Estimate job count and compute tier for an experiment config.", args_schema=ExperimentDraftInput),
        StructuredTool.from_function(compare_experiment_configurations, name="compare_experiment_configurations", description="Compare configuration differences between two experiments.", args_schema=CompareConfigsInput),
        StructuredTool.from_function(start_experiment, name="start_experiment", description="Request explicit user approval to start an experiment run.", args_schema=StartExperimentInput),
        StructuredTool.from_function(get_experiment_status, name="get_experiment_status", description="Get live status and job counts for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(get_experiment_logs, name="get_experiment_logs", description="Get recent execution event logs for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(cancel_experiment, name="cancel_experiment", description="Request cancellation of a running experiment.", args_schema=RunIdInput),
        StructuredTool.from_function(retry_failed_experiment, name="retry_failed_experiment", description="Retry failed jobs in a completed/failed run.", args_schema=RunIdInput),
        StructuredTool.from_function(get_experiment_results, name="get_experiment_results", description="Get full utility results, uncertainty, and deterministic recommendations.", args_schema=RunIdInput),
        StructuredTool.from_function(compare_experiment_runs, name="compare_experiment_runs", description="Compare outcomes across multiple run IDs.", args_schema=CompareRunsInput),
        StructuredTool.from_function(analyse_utility, name="analyse_utility", description="Analyse downstream utility deltas and CIs for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(analyse_fidelity, name="analyse_fidelity", description="Analyse statistical fidelity metrics for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(analyse_privacy, name="analyse_privacy", description="Analyse empirical privacy diagnostics (DCR, exact matches) for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(compare_shap_importance, name="compare_shap_importance", description="Compare SHAP feature importances for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(generate_followup_experiment, name="generate_followup_experiment", description="Propose a targeted follow-up experiment draft based on a completed run.", args_schema=RunIdInput),
        StructuredTool.from_function(generate_research_report, name="generate_research_report", description="Generate a reproducible 19-section HTML research report for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(export_synthetic_dataset, name="export_synthetic_dataset", description="Get download link for a generated synthetic CSV artifact.", args_schema=ExportSyntheticInput),
        StructuredTool.from_function(select_candidate, name="select_candidate", description="Retrieve the deterministic validation-based candidate selection and policy for a run_id.", args_schema=RunIdInput),
        StructuredTool.from_function(compare_candidates, name="compare_candidates", description="Compare all ranked candidate configurations for a run_id.", args_schema=RunIdInput),
    ]

    return lc_tools, pending_approval_holder
