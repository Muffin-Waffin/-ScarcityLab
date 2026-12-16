"""Experiment Designer, Run Execution, Results Lab, Synthetic Explorer, and Reports routes."""

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.auth_service import (
    AuthError,
    assert_dataset_owner,
    assert_experiment_owner,
    assert_project_owner,
    assert_run_owner,
    resolve_owner_id,
)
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
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            pid = request.query_params.get("project_id")
            if pid:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, pid)
            exps = await asyncio.to_thread(repo.list_experiments, pid, owner_id)
            return JSONResponse({"experiments": exps})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def validate_experiment(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            ver = await asyncio.to_thread(repo.get_dataset_version, str(body.get("dataset_version_id", "")).strip())
            if ver:
                await asyncio.to_thread(assert_dataset_owner, repo, owner_id, ver["dataset_id"])
            res = await asyncio.to_thread(exp_svc.validate_config, body)
            return JSONResponse(
                {
                    "valid": True,
                    "configuration": res["configuration"],
                    "execution_matrix": res["execution_matrix"],
                    "warnings": res["warnings"],
                }
            )
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except ExperimentValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def create_experiment(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            ver = await asyncio.to_thread(repo.get_dataset_version, str(body.get("dataset_version_id", "")).strip())
            if ver:
                await asyncio.to_thread(assert_dataset_owner, repo, owner_id, ver["dataset_id"])
            res = await asyncio.to_thread(exp_svc.create_validated_experiment, body)
            return JSONResponse(res, status_code=201)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except ExperimentValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def get_experiment(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            exp = await asyncio.to_thread(assert_experiment_owner, repo, owner_id, request.path_params["experiment_id"])
            runs = await asyncio.to_thread(repo.list_runs, exp["id"], owner_id)
            return JSONResponse({"experiment": exp, "runs": runs})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def launch_run(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            exp_id = request.path_params["experiment_id"]
            await asyncio.to_thread(assert_experiment_owner, repo, owner_id, exp_id)
            run = await asyncio.to_thread(worker.launch_run, exp_id)
            return JSONResponse({"run": run}, status_code=202)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def list_runs(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            exp_id = request.path_params["experiment_id"]
            await asyncio.to_thread(assert_experiment_owner, repo, owner_id, exp_id)
            runs = await asyncio.to_thread(repo.list_runs, exp_id, owner_id)
            return JSONResponse({"runs": runs})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def get_run_status(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            run, exp = await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
            jobs = await asyncio.to_thread(repo.list_run_jobs, run_id)
            after_id = int(request.query_params.get("after_event_id", "0"))
            events = await asyncio.to_thread(repo.list_run_events, run_id, after_id)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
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
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
            await asyncio.to_thread(repo.request_cancel_run, run_id)
            await asyncio.to_thread(repo.add_run_event, run_id, "WARN", "cancel_requested", "Cancellation requested by user.")
            run = await asyncio.to_thread(repo.get_run, run_id)
            return JSONResponse({"run": run})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def retry_failed(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
            run = await asyncio.to_thread(worker.retry_failed, run_id)
            return JSONResponse({"run": run}, status_code=202)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def get_run_results(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            run, exp = await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        jobs = await asyncio.to_thread(repo.list_run_jobs, run_id)
        metrics = await asyncio.to_thread(repo.list_metric_results, run_id)
        diagnostics = await asyncio.to_thread(repo.list_diagnostic_results, run_id)
        artifacts = await asyncio.to_thread(repo.list_artifacts, run_id)
        primary_metric = (exp["configuration"].get("primary_metric", "f1") if exp else "f1")
        mode = (exp["configuration"].get("mode") or exp.get("mode") or "augmentation") if exp else "augmentation"
        has_target = bool(exp["configuration"].get("has_target", bool(exp.get("target_column")))) if exp else True
        recommendation = evaluate_recommendations(
            run, jobs, metrics, diagnostics, primary_metric=primary_metric, mode=mode, has_target=has_target
        )
        selection = repo.get_candidate_selection(run_id)

        # Build flat job-level utility rows (validation/precomputed_test ONLY) + separate final_test_metrics
        m_by_job: dict[str, dict[str, Any]] = {}
        final_test_by_job: dict[str, dict[str, Any]] = {}
        for m in metrics:
            if m.get("evaluation_split") == "final_test":
                entry = final_test_by_job.setdefault(m["run_job_id"], {"support": m["support"]})
                entry[m["metric_name"]] = m["metric_value"]
            else:
                entry = m_by_job.setdefault(m["run_job_id"], {"support": m["support"]})
                entry[m["metric_name"]] = m["metric_value"]

        utility_rows = []
        final_test_metrics = []
        for j in jobs:
            if j["status"] != "COMPLETED":
                continue
            if j["id"] in final_test_by_job:
                fm = final_test_by_job[j["id"]]
                final_test_metrics.append(
                    {
                        "job_id": j["id"],
                        "generator": j["generator_name"] or "real_only",
                        "scarcity_level": j["scarcity_level"],
                        "synthetic_ratio": j["synthetic_ratio"] or 0.0,
                        "classifier": j["classifier_name"],
                        "accuracy": fm.get("accuracy"),
                        "precision": fm.get("precision"),
                        "recall": fm.get("recall"),
                        "f1": fm.get("f1"),
                        "roc_auc": fm.get("roc_auc"),
                        "pr_auc": fm.get("pr_auc"),
                        "support": fm.get("support", {}),
                    }
                )
            if j["classifier_name"] == "none":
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
                "mode": mode,
                "has_target": has_target,
                "utility_rows": utility_rows,
                "final_test_metrics": final_test_metrics,
                "aggregated_curves": aggregated_curves,
                "diagnostics": diagnostics,
                "artifacts": artifacts,
                "recommendation": recommendation,
                "selection": selection,
            }
        )

    async def synthetic_explorer_preview(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            run, exp = await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        version = await asyncio.to_thread(repo.get_dataset_version, exp["dataset_version_id"]) if exp else None
        if not exp or not version:
            return api_error("NOT_FOUND", "Dataset version missing.", status_code=404)

        view = request.query_params.get("view", "synthetic")
        artifact_id = request.query_params.get("artifact_id")
        page = max(1, int(request.query_params.get("page", "1")))
        page_size = min(100, max(5, int(request.query_params.get("page_size", "20"))))
        feature = request.query_params.get("feature")
        search = (request.query_params.get("search") or "").strip().lower()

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

        if search and not target_df.empty:
            mask = target_df.astype(str).apply(lambda col: col.str.lower().str.contains(search, regex=False)).any(axis=1)
            target_df = target_df[mask]

        total = int(len(target_df))
        offset = (page - 1) * page_size
        slice_df = target_df.iloc[offset : offset + page_size]
        rows = slice_df.where(pd.notnull(slice_df), None).to_dict(orient="records")

        # Optional feature distribution overlay (real dev vs synthetic) + column summary stats
        dist = None
        target_col_opt = exp.get("target_column") or None
        num_cols, cat_cols = get_feature_types(real_dev.drop(columns=["_provenance"]), target_col_opt)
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

        column_stats: list[dict[str, Any]] = []
        for col in num_cols[:12]:
            r_s = pd.to_numeric(real_dev[col], errors="coerce").dropna()
            s_s = pd.to_numeric(synth_df[col], errors="coerce").dropna() if (not synth_df.empty and col in synth_df.columns) else pd.Series(dtype=float)
            column_stats.append({
                "column": col,
                "type": "numeric",
                "real_mean": round(float(r_s.mean()), 4) if len(r_s) else None,
                "synth_mean": round(float(s_s.mean()), 4) if len(s_s) else None,
                "real_std": round(float(r_s.std()), 4) if len(r_s) else None,
                "synth_std": round(float(s_s.std()), 4) if len(s_s) else None,
            })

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
                "column_stats": column_stats,
            }
        )

    async def download_artifact(request: Request) -> JSONResponse | FileResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            art = await asyncio.to_thread(repo.get_artifact, request.path_params["artifact_id"])
            if not art or not Path(art["storage_path"]).exists():
                return api_error("ARTIFACT_NOT_FOUND", "Artifact not found.", status_code=404)
            if art.get("run_id"):
                await asyncio.to_thread(assert_run_owner, repo, owner_id, art["run_id"])
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        fmt = (request.query_params.get("format") or "").strip().lower()
        if fmt == "parquet" and art["artifact_type"] == "synthetic_csv":
            pq_path = Path(art["storage_path"]).with_suffix(".parquet")
            if not pq_path.exists():
                await asyncio.to_thread(lambda: pd.read_csv(art["storage_path"]).to_parquet(pq_path, index=False))
            pq_name = Path(art["filename"]).with_suffix(".parquet").name
            return FileResponse(pq_path, media_type="application/octet-stream", filename=pq_name)
        return FileResponse(art["storage_path"], media_type=art["mime_type"], filename=art["filename"])

    async def export_selected_dataset(request: Request) -> JSONResponse | FileResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            run, exp = await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        fmt = (request.query_params.get("format") or (exp["configuration"].get("export_format", "csv") if exp else "csv")).strip().lower()
        if fmt not in ("csv", "parquet"):
            return api_error("INVALID_EXPORT_FORMAT", "Export format must be csv or parquet.", status_code=400)

        csv_arts = [a for a in repo.list_artifacts(run_id) if a["artifact_type"] == "synthetic_csv"]
        if not csv_arts:
            return api_error("EXPORT_NOT_FOUND", "No synthetic dataset artifact found for this run.", status_code=404)

        sel = repo.get_candidate_selection(run_id)
        selected = (sel or {}).get("selected_candidate")
        chosen = csv_arts[0]
        if selected:
            gen = str(selected.get("generator", ""))
            matched = [a for a in csv_arts if gen and gen in str(a.get("filename", ""))]
            if matched:
                chosen = matched[0]

        src_path = Path(chosen["storage_path"])
        if not src_path.exists():
            return api_error("ARTIFACT_NOT_FOUND", "Artifact file missing on disk.", status_code=404)

        req_rows = exp["configuration"].get("requested_rows") if exp else None
        if req_rows is not None:
            df_check = pd.read_csv(src_path)
            if len(df_check) != int(req_rows):
                return api_error(
                    "OUTPUT_COUNT_MISMATCH",
                    f"Exported dataset has {len(df_check)} rows instead of requested {req_rows}.",
                    status_code=500,
                )

        if fmt == "parquet":
            pq_path = src_path.with_suffix(".parquet")
            if not pq_path.exists():
                pd.read_csv(src_path).to_parquet(pq_path, index=False)
            return FileResponse(pq_path, media_type="application/octet-stream", filename=Path(chosen["filename"]).with_suffix(".parquet").name)
        return FileResponse(src_path, media_type="text/csv", filename=chosen["filename"])

    async def create_report(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            run_id = request.path_params["run_id"]
            await asyncio.to_thread(assert_run_owner, repo, owner_id, run_id)
            rep = await asyncio.to_thread(rep_svc.generate_html_report, run_id)
            return JSONResponse({"report": rep}, status_code=201)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except ValueError as exc:
            return api_error("REPORT_ERROR", str(exc), status_code=404)

    async def list_reports(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            reports = await asyncio.to_thread(repo.list_reports, owner_id)
            return JSONResponse({"reports": reports})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def download_report(request: Request) -> JSONResponse | FileResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            rep = await asyncio.to_thread(repo.get_report, request.path_params["report_id"])
            if not rep or not Path(rep["storage_path"]).exists():
                return api_error("REPORT_NOT_FOUND", "Report not found.", status_code=404)
            await asyncio.to_thread(assert_run_owner, repo, owner_id, rep["run_id"])
            return FileResponse(rep["storage_path"], media_type="text/html", filename=f"{rep['id']}.html")
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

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
        Route("/api/runs/{run_id:str}/export", export_selected_dataset, methods=["GET"]),
        Route("/api/artifacts/{artifact_id:str}/download", download_artifact, methods=["GET"]),
        Route("/api/runs/{run_id:str}/reports", create_report, methods=["POST"]),
        Route("/api/reports", list_reports, methods=["GET"]),
        Route("/api/reports/{report_id:str}/download", download_report, methods=["GET"]),
    ]
