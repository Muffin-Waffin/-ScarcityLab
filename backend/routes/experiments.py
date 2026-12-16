"""Experiment Designer, Run Execution, Results Lab, Synthetic Explorer, and Reports routes."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.errors import api_error
from backend.services.experiment_service import ExperimentService, ExperimentValidationError
from backend.services.recommendation_service import compute_uncertainty, evaluate_recommendations
from backend.services.report_service import ReportService
from backend.workers.experiment_worker import ExperimentWorker
from src.preprocessing import get_feature_types


def make_experiment_routes(
    repo: Repository,
    exp_svc: ExperimentService,
    worker: ExperimentWorker,
    rep_svc: ReportService,
) -> list[Route]:
    async def list_experiments(request: Request) -> JSONResponse:
        pid = request.query_params.get("project_id")
        return JSONResponse({"experiments": repo.list_experiments(pid)})

    async def validate_experiment(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            res = exp_svc.validate_config(body)
            return JSONResponse(
                {
                    "valid": True,
                    "configuration": res["configuration"],
                    "execution_matrix": res["execution_matrix"],
                    "warnings": res["warnings"],
                }
            )
        except ExperimentValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def create_experiment(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            res = exp_svc.create_validated_experiment(body)
            return JSONResponse(res, status_code=201)
        except ExperimentValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def get_experiment(request: Request) -> JSONResponse:
        exp = repo.get_experiment(request.path_params["experiment_id"])
        if not exp:
            return api_error("EXPERIMENT_NOT_FOUND", "Experiment not found.", status_code=404)
        runs = repo.list_runs(exp["id"])
        return JSONResponse({"experiment": exp, "runs": runs})

    async def launch_run(request: Request) -> JSONResponse:
        exp_id = request.path_params["experiment_id"]
        exp = repo.get_experiment(exp_id)
        if not exp:
            return api_error("EXPERIMENT_NOT_FOUND", "Experiment not found.", status_code=404)
        run = worker.launch_run(exp_id)
        return JSONResponse({"run": run}, status_code=202)

    async def list_runs(request: Request) -> JSONResponse:
        exp_id = request.path_params["experiment_id"]
        return JSONResponse({"runs": repo.list_runs(exp_id)})

    async def get_run_status(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run = repo.get_run(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)
        exp = repo.get_experiment(run["experiment_id"])
        jobs = repo.list_run_jobs(run_id)
        after_id = int(request.query_params.get("after_event_id", "0"))
        events = repo.list_run_events(run_id, after_id=after_id)
        counts = {
            "total": len(jobs),
            "completed": sum(1 for j in jobs if j["status"] == "COMPLETED"),
            "running": sum(1 for j in jobs if j["status"] == "RUNNING"),
            "queued": sum(1 for j in jobs if j["status"] == "QUEUED"),
            "failed": sum(1 for j in jobs if j["status"] == "FAILED"),
            "cancelled": sum(1 for j in jobs if j["status"] == "CANCELLED"),
        }
        return JSONResponse(
            {
                "run": run,
                "experiment": exp,
                "counts": counts,
                "jobs": jobs,
                "events": events,
            }
        )

    async def cancel_run(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run = repo.get_run(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)
        repo.request_cancel_run(run_id)
        repo.add_run_event(run_id, "WARN", "cancel_requested", "Cancellation requested by user.")
        return JSONResponse({"run": repo.get_run(run_id)})

    async def retry_failed(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run = worker.retry_failed(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)
        return JSONResponse({"run": run}, status_code=202)

    async def get_run_results(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run = repo.get_run(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)
        exp = repo.get_experiment(run["experiment_id"])
        jobs = repo.list_run_jobs(run_id)
        metrics = repo.list_metric_results(run_id)
        diagnostics = repo.list_diagnostic_results(run_id)
        artifacts = repo.list_artifacts(run_id)
        primary_metric = (exp["configuration"].get("primary_metric", "f1") if exp else "f1")
        recommendation = evaluate_recommendations(run, jobs, metrics, diagnostics, primary_metric=primary_metric)

        # Build flat job-level utility rows + uncertainty aggregates
        m_by_job: dict[str, dict[str, Any]] = {}
        for m in metrics:
            entry = m_by_job.setdefault(m["run_job_id"], {"support": m["support"]})
            entry[m["metric_name"]] = m["metric_value"]

        utility_rows = []
        for j in jobs:
            if j["status"] != "COMPLETED":
                continue
            jm = m_by_job.get(j["id"], {})
            utility_rows.append(
                {
                    "job_id": j["id"],
                    "scarcity_level": j["scarcity_level"],
                    "repetition_index": j["repetition_index"],
                    "generator": j["generator_name"] or "real_only",
                    "synthetic_ratio": j["synthetic_ratio"] or 0.0,
                    "classifier": j["classifier_name"],
                    "accuracy": jm.get("accuracy"),
                    "precision": jm.get("precision"),
                    "recall": jm.get("recall"),
                    "f1": jm.get("f1"),
                    "roc_auc": jm.get("roc_auc"),
                    "pr_auc": jm.get("pr_auc"),
                    "support": jm.get("support", {}),
                }
            )

        # Aggregate curve points (mean, std, ci_low, ci_high) for every metric
        curve_groups: dict[tuple[float, str, float, str], list[dict[str, Any]]] = {}
        for r in utility_rows:
            key = (float(r["scarcity_level"]), str(r["generator"]), float(r["synthetic_ratio"]), str(r["classifier"]))
            curve_groups.setdefault(key, []).append(r)

        aggregated_curves = []
        for (sc, gen, rat, clf), items in curve_groups.items():
            agg: dict[str, Any] = {
                "scarcity_level": sc,
                "generator": gen,
                "synthetic_ratio": rat,
                "classifier": clf,
                "n_runs": len(items),
            }
            for mname in ("f1", "pr_auc", "roc_auc", "accuracy", "precision", "recall"):
                vals = [float(x[mname]) for x in items if x.get(mname) is not None]
                agg[mname] = compute_uncertainty(vals)
            aggregated_curves.append(agg)

        return JSONResponse(
            {
                "run": run,
                "experiment": exp,
                "utility_rows": utility_rows,
                "aggregated_curves": aggregated_curves,
                "diagnostics": diagnostics,
                "artifacts": artifacts,
                "recommendation": recommendation,
            }
        )

    async def synthetic_explorer_preview(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run = repo.get_run(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)
        exp = repo.get_experiment(run["experiment_id"])
        version = repo.get_dataset_version(exp["dataset_version_id"]) if exp else None
        if not exp or not version:
            return api_error("NOT_FOUND", "Dataset version missing.", status_code=404)

        view = request.query_params.get("view", "synthetic")
        artifact_id = request.query_params.get("artifact_id")
        page = max(1, int(request.query_params.get("page", "1")))
        page_size = min(100, max(5, int(request.query_params.get("page_size", "20"))))
        feature = request.query_params.get("feature")

        # Load real training subset (80% dev only — NEVER expose sealed final test!)
        real_full = pd.read_csv(version["file_path"])
        dev_count = int(round(len(real_full) * 0.8))
        real_dev = real_full.iloc[:dev_count].copy()
        real_dev["_provenance"] = "REAL"

        synth_df = pd.DataFrame()
        art = repo.get_artifact(artifact_id) if artifact_id else None
        if art is None:
            arts = [a for a in repo.list_artifacts(run_id) if a["artifact_type"] == "synthetic_csv"]
            art = arts[0] if arts else None
        if art and Path(art["storage_path"]).exists():
            synth_df = pd.read_csv(art["storage_path"])
            synth_df["_provenance"] = "SYNTHETIC"

        if view == "real":
            target_df = real_dev
        elif view == "combined" and not synth_df.empty:
            common = [c for c in real_dev.columns if c in synth_df.columns]
            target_df = pd.concat([real_dev[common], synth_df[common]], ignore_index=True)
        else:
            target_df = synth_df if not synth_df.empty else real_dev

        total = int(len(target_df))
        offset = (page - 1) * page_size
        slice_df = target_df.iloc[offset : offset + page_size]
        rows = slice_df.where(pd.notnull(slice_df), None).to_dict(orient="records")

        # Optional feature distribution overlay (real dev vs synthetic)
        dist = None
        num_cols, _ = get_feature_types(real_dev.drop(columns=["_provenance"]), exp["target_column"])
        feat = feature if feature in num_cols else (num_cols[0] if num_cols else None)
        if feat and not synth_df.empty and feat in synth_df.columns:
            r_vals = pd.to_numeric(real_dev[feat], errors="coerce").dropna().to_numpy(dtype=float)
            s_vals = pd.to_numeric(synth_df[feat], errors="coerce").dropna().to_numpy(dtype=float)
            if len(r_vals) > 0 and len(s_vals) > 0:
                edges = np.linspace(float(min(r_vals.min(), s_vals.min())), float(max(r_vals.max(), s_vals.max())) + 1e-9, 11)
                rh, _ = np.histogram(r_vals, bins=edges)
                sh, _ = np.histogram(s_vals, bins=edges)
                dist = {
                    "feature": feat,
                    "numeric_features": num_cols,
                    "bins": [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(edges) - 1)],
                    "real_density": [round(float(x / max(1, rh.sum())), 4) for x in rh],
                    "synth_density": [round(float(x / max(1, sh.sum())), 4) for x in sh],
                }

        return JSONResponse(
            {
                "view": view,
                "artifact": art,
                "total_rows": total,
                "page": page,
                "page_size": page_size,
                "columns": list(target_df.columns),
                "rows": rows,
                "distribution": dist,
            }
        )

    async def download_artifact(request: Request) -> JSONResponse | FileResponse:
        art = repo.get_artifact(request.path_params["artifact_id"])
        if not art or not Path(art["storage_path"]).exists():
            return api_error("ARTIFACT_NOT_FOUND", "Artifact not found.", status_code=404)
        return FileResponse(art["storage_path"], media_type=art["mime_type"], filename=art["filename"])

    async def create_report(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        try:
            rep = rep_svc.generate_html_report(run_id)
            return JSONResponse({"report": rep}, status_code=201)
        except ValueError as exc:
            return api_error("REPORT_ERROR", str(exc), status_code=404)

    async def list_reports(request: Request) -> JSONResponse:
        return JSONResponse({"reports": repo.list_reports()})

    async def download_report(request: Request) -> JSONResponse | FileResponse:
        rep = repo.get_report(request.path_params["report_id"])
        if not rep or not Path(rep["storage_path"]).exists():
            return api_error("REPORT_NOT_FOUND", "Report not found.", status_code=404)
        return FileResponse(rep["storage_path"], media_type="text/html", filename=f"{rep['id']}.html")

    return [
        Route("/api/experiments", list_experiments, methods=["GET"]),
        Route("/api/experiments/validate", validate_experiment, methods=["POST"]),
        Route("/api/experiments", create_experiment, methods=["POST"]),
        Route("/api/experiments/{experiment_id:str}", get_experiment, methods=["GET"]),
        Route("/api/experiments/{experiment_id:str}/runs", launch_run, methods=["POST"]),
        Route("/api/experiments/{experiment_id:str}/runs", list_runs, methods=["GET"]),
        Route("/api/runs/{run_id:str}/status", get_run_status, methods=["GET"]),
        Route("/api/runs/{run_id:str}/cancel", cancel_run, methods=["POST"]),
        Route("/api/runs/{run_id:str}/retry-failed", retry_failed, methods=["POST"]),
        Route("/api/runs/{run_id:str}/results", get_run_results, methods=["GET"]),
        Route("/api/runs/{run_id:str}/synthetic/preview", synthetic_explorer_preview, methods=["GET"]),
        Route("/api/artifacts/{artifact_id:str}/download", download_artifact, methods=["GET"]),
        Route("/api/runs/{run_id:str}/reports", create_report, methods=["POST"]),
        Route("/api/reports", list_reports, methods=["GET"]),
        Route("/api/reports/{report_id:str}/download", download_report, methods=["GET"]),
    ]
