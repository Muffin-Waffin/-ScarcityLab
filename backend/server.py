"""Starlette + Uvicorn ASGI backend serving REST APIs and the design-taste-frontend UI."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import ExperimentConfig
from src.data_loader import SUPPORTED_DATASETS, load_dataset
from src.evaluate_fidelity import evaluate_statistical_fidelity
from src.evaluate_privacy import evaluate_quality_and_privacy
from src.evaluate_utility import evaluate_classifier
from src.generators import generate_synthetic_data
from src.models import build_classifier
from src.pii_scanner import apply_pii_actions, scan_dataframe_for_pii
from src.preprocessing import (
    create_scarcity_splits,
    get_feature_types,
    impute_and_clip_for_generation,
)
from backend.persistence.database import init_db, is_postgres
from backend.persistence.repository import Repository
from backend.routes.auth import make_auth_routes
from backend.routes.conversations import make_conversation_routes
from backend.routes.datasets import make_dataset_routes
from backend.routes.experiments import make_experiment_routes
from backend.routes.projects import make_project_routes
from backend.services.auth_service import AuthService
from backend.services.dataset_service import DatasetService
from backend.services.demo_service import ensure_demo_benchmark_seeded
from backend.services.experiment_service import ExperimentService
from backend.services.orchestrator_service import ResearchOrchestrator
from backend.services.report_service import ReportService
from backend.services.tools_service import ResearchTools
from backend.workers.experiment_worker import ExperimentWorker


CONFIG = ExperimentConfig()
WEB_DIST_DIR = CONFIG.project_root / "web" / "dist"
STATIC_DIR = WEB_DIST_DIR
UPLOADS_DIR = CONFIG.results_dir / "uploads"
STUDIO_OUT_DIR = CONFIG.results_dir / "studio_outputs"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS: dict[str, dict[str, Any]] = {}

# Initialize SQLite persistence, services, and seed verified precomputed credit_g demo
init_db()
REPO = Repository()
REPO.ensure_default_project()
AUTH_SVC = AuthService(REPO)
DATASET_SVC = DatasetService(REPO, CONFIG)
EXP_SVC = ExperimentService(REPO, CONFIG)
EXP_WORKER = ExperimentWorker(REPO, CONFIG)
REPORT_SVC = ReportService(REPO, CONFIG)
TOOLS_SVC = ResearchTools(REPO, DATASET_SVC, EXP_SVC, EXP_WORKER, REPORT_SVC)
ORCHESTRATOR_SVC = ResearchOrchestrator(REPO, TOOLS_SVC, DATASET_SVC)
ensure_demo_benchmark_seeded(REPO, CONFIG)


def _read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV file if it exists, otherwise return an empty DataFrame."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts (NaNs -> None)."""
    if df.empty:
        return []
    return df.where(pd.notnull(df), None).to_dict(orient="records")


async def health(request: Request) -> JSONResponse:
    """Return server health, database connectivity, and available result counts."""
    util_df = _read_csv_safe(CONFIG.results_dir / "utility_results.csv")
    fid_df = _read_csv_safe(CONFIG.results_dir / "fidelity_results.csv")
    priv_df = _read_csv_safe(CONFIG.results_dir / "privacy_results.csv")
    db_ok = True
    try:
        REPO.list_projects()
    except Exception:
        db_ok = False

    return JSONResponse(
        {
            "status": "ok" if db_ok else "degraded",
            "database": "ok" if db_ok else "error",
            "database_backend": "postgresql" if is_postgres() else "sqlite",
            "frontend_ready": WEB_DIST_DIR.exists(),
            "dataset": CONFIG.dataset_name,
            "supported_datasets": list(SUPPORTED_DATASETS.keys()),
            "generators": list(CONFIG.generators),
            "classifiers": list(CONFIG.classifiers),
            "results_ready": not util_df.empty,
            "counts": {
                "utility": int(len(util_df)),
                "fidelity": int(len(fid_df)),
                "privacy": int(len(priv_df)),
            },
        },
        status_code=200 if db_ok else 503,
    )


async def results_summary(request: Request) -> JSONResponse:
    """Return aggregated KPIs across utility, fidelity, and privacy."""
    util_df = _read_csv_safe(CONFIG.results_dir / "utility_results.csv")
    fid_df = _read_csv_safe(CONFIG.results_dir / "fidelity_results.csv")
    priv_df = _read_csv_safe(CONFIG.results_dir / "privacy_results.csv")

    if util_df.empty:
        return JSONResponse({"results_ready": False}, status_code=200)

    aug = util_df[util_df["generator"] != "real_only"].copy()
    best_overall = aug.sort_values("f1_delta", ascending=False).iloc[0].to_dict() if not aug.empty else {}

    best_by_scarcity = []
    for scarcity, grp in aug.groupby("scarcity_level"):
        row = grp.sort_values("f1_delta", ascending=False).iloc[0]
        best_by_scarcity.append(
            {
                "scarcity_level": float(scarcity),
                "classifier": str(row["classifier"]),
                "generator": str(row["generator"]),
                "synthetic_ratio": float(row["synthetic_ratio"]),
                "f1": float(row["f1"]),
                "f1_delta": float(row["f1_delta"]),
            }
        )

    fidelity_by_gen = (
        _df_records(
            fid_df.groupby("generator", as_index=False)[
                ["mean_ks_stat", "mean_norm_wasserstein", "mean_cat_tvd", "corr_matrix_mae"]
            ].mean()
        )
        if not fid_df.empty
        else []
    )

    privacy_by_gen = (
        _df_records(
            priv_df.groupby("generator", as_index=False)[
                [
                    "invalid_record_rate",
                    "synth_internal_dup_rate",
                    "exact_real_match_rate",
                    "dcr_train_to_test_ratio",
                ]
            ].mean()
        )
        if not priv_df.empty
        else []
    )

    return JSONResponse(
        {
            "results_ready": True,
            "dataset": str(util_df["dataset"].iloc[0]),
            "total_runs": int(len(util_df)),
            "best_overall": best_overall,
            "best_by_scarcity": best_by_scarcity,
            "fidelity_by_generator": fidelity_by_gen,
            "privacy_by_generator": privacy_by_gen,
        }
    )


def _filter_df(df: pd.DataFrame, params: Any) -> pd.DataFrame:
    """Apply optional query-parameter filters to a results DataFrame."""
    if df.empty:
        return df
    out = df.copy()
    for col, cast in (
        ("scarcity_level", float),
        ("generator", str),
        ("classifier", str),
        ("synthetic_ratio", float),
    ):
        val = params.get(col)
        if val is not None and val != "" and col in out.columns:
            try:
                out = out[out[col] == cast(val)]
            except ValueError:
                pass
    return out


async def results_utility(request: Request) -> JSONResponse:
    """Return utility evaluation records with optional query filters."""
    df = _filter_df(_read_csv_safe(CONFIG.results_dir / "utility_results.csv"), request.query_params)
    return JSONResponse({"records": _df_records(df)})


async def results_fidelity(request: Request) -> JSONResponse:
    """Return statistical fidelity records with optional query filters."""
    df = _filter_df(_read_csv_safe(CONFIG.results_dir / "fidelity_results.csv"), request.query_params)
    return JSONResponse({"records": _df_records(df)})


async def results_privacy(request: Request) -> JSONResponse:
    """Return data quality and privacy/DCR records with optional query filters."""
    df = _filter_df(_read_csv_safe(CONFIG.results_dir / "privacy_results.csv"), request.query_params)
    return JSONResponse({"records": _df_records(df)})


async def synthetic_preview(request: Request) -> JSONResponse:
    """Return sample rows from a generated synthetic CSV file."""
    params = request.query_params
    dataset = params.get("dataset", CONFIG.dataset_name)
    generator = params.get("generator", "gaussian_copula")
    try:
        scarcity = float(params.get("scarcity_level", "0.1"))
        ratio = float(params.get("synthetic_ratio", "1.0"))
        limit = min(50, max(1, int(params.get("limit", "15"))))
    except ValueError:
        return JSONResponse({"error": "Invalid numeric query parameter."}, status_code=400)

    if dataset not in SUPPORTED_DATASETS:
        return JSONResponse({"error": f"Unknown dataset: {dataset}"}, status_code=400)
    if generator not in CONFIG.generators:
        return JSONResponse({"error": f"Unknown generator: {generator}"}, status_code=400)

    scarcity_pct = int(round(scarcity * 100))
    csv_path = CONFIG.synthetic_dir / f"{dataset}_scarcity{scarcity_pct}_{generator}_ratio{ratio}.csv"
    if not csv_path.exists():
        return JSONResponse({"error": f"Synthetic file not found: {csv_path.name}"}, status_code=404)

    df = pd.read_csv(csv_path)
    sample = df.head(limit)
    return JSONResponse(
        {
            "file": csv_path.name,
            "total_rows": int(len(df)),
            "columns": list(sample.columns),
            "rows": _df_records(sample),
        }
    )


async def get_figure(request: Request) -> JSONResponse | FileResponse:
    """Serve a generated figure PNG from results/figures safely."""
    filename = request.path_params["filename"]
    safe_name = Path(filename).name
    fig_path = (CONFIG.figures_dir / safe_name).resolve()
    if not fig_path.exists() or fig_path.parent != CONFIG.figures_dir.resolve():
        return JSONResponse({"error": "Figure not found."}, status_code=404)
    return FileResponse(fig_path, media_type="image/png")


def _execute_experiment_job(job_id: str, payload: dict[str, Any]) -> None:
    """Run a single controlled synthetic-augmentation experiment synchronously."""
    try:
        dataset_name = payload["dataset"]
        scarcity = float(payload["scarcity_level"])
        generator = payload["generator"]
        ratio = float(payload["synthetic_ratio"])
        classifier_name = payload["classifier"]
        epochs = int(payload["epochs"])

        df, target_col = load_dataset(dataset_name, CONFIG.data_raw_dir)
        splits = create_scarcity_splits(
            df,
            target_col=target_col,
            test_size=CONFIG.test_size,
            scarcity_levels=(scarcity,),
            random_seed=CONFIG.random_seed,
        )
        real_raw = splits.subsets[scarcity]
        real_train, test_clean = impute_and_clip_for_generation(
            real_raw, splits.test_df, target_col
        )

        # Baseline real-only
        base_pipe = build_classifier(classifier_name, real_train, target_col, CONFIG.random_seed)
        base_metrics = evaluate_classifier(base_pipe, real_train, test_clean, target_col)

        # Synthetic generation + augmented evaluation
        n_synth = max(10, int(round(len(real_train) * ratio)))
        synth_df = generate_synthetic_data(
            real_train,
            target_col=target_col,
            generator_name=generator,
            num_samples=n_synth,
            epochs=epochs,
            batch_size=CONFIG.batch_size,
            random_seed=CONFIG.random_seed,
        )
        aug_train = pd.concat([real_train, synth_df], ignore_index=True)
        aug_pipe = build_classifier(classifier_name, aug_train, target_col, CONFIG.random_seed)
        aug_metrics = evaluate_classifier(aug_pipe, aug_train, test_clean, target_col)
        aug_metrics["f1_delta"] = float(aug_metrics["f1"] - base_metrics["f1"])

        fidelity = evaluate_statistical_fidelity(real_train, synth_df, target_col)
        privacy = evaluate_quality_and_privacy(real_train, test_clean, synth_df, target_col)

        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "params": payload,
            "n_real": int(len(real_train)),
            "n_synth": int(len(synth_df)),
            "baseline": base_metrics,
            "augmented": aug_metrics,
            "fidelity": fidelity,
            "privacy": privacy,
        }
    except Exception as exc:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "failed",
            "error": str(exc),
        }


async def run_experiment_endpoint(request: Request) -> JSONResponse:
    """Validate experiment parameters and launch a background evaluation job."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    dataset = body.get("dataset", "breast_cancer")
    generator = body.get("generator", "gaussian_copula")
    classifier = body.get("classifier", "random_forest")
    try:
        scarcity = float(body.get("scarcity_level", 0.25))
        ratio = float(body.get("synthetic_ratio", 1.0))
        epochs = int(body.get("epochs", 30))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid numeric parameter."}, status_code=400)

    if dataset not in SUPPORTED_DATASETS:
        return JSONResponse({"error": f"Unsupported dataset: {dataset}"}, status_code=400)
    if generator not in CONFIG.generators:
        return JSONResponse({"error": f"Unsupported generator: {generator}"}, status_code=400)
    if classifier not in CONFIG.classifiers:
        return JSONResponse({"error": f"Unsupported classifier: {classifier}"}, status_code=400)
    if not (0.05 <= scarcity <= 1.0) or not (0.25 <= ratio <= 5.0) or not (5 <= epochs <= 300):
        return JSONResponse({"error": "Parameters out of allowed bounds."}, status_code=400)

    job_id = str(uuid.uuid4())[:8]
    payload = {
        "dataset": dataset,
        "scarcity_level": scarcity,
        "generator": generator,
        "synthetic_ratio": ratio,
        "classifier": classifier,
        "epochs": epochs,
    }
    _JOBS[job_id] = {"job_id": job_id, "status": "running", "params": payload}
    _EXECUTOR.submit(_execute_experiment_job, job_id, payload)
    return JSONResponse({"job_id": job_id, "status": "running"}, status_code=202)


async def experiment_status(request: Request) -> JSONResponse:
    """Return status and results for a background experiment job."""
    job_id = request.path_params["job_id"]
    job = _JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    return JSONResponse(job)


def _execute_pytest_job(job_id: str) -> None:
    """Run the ML pipeline pytest suite in a subprocess for live presentation demos."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-v"],
            cwd=str(CONFIG.project_root),
            capture_output=True,
            text=True,
            timeout=120,
        )
        duration = round(time.perf_counter() - t0, 2)
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "completed" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "duration_s": duration,
            "output": proc.stdout + ("\n" + proc.stderr if proc.stderr else ""),
        }
    except Exception as exc:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "failed",
            "error": str(exc),
        }


async def run_tests_endpoint(request: Request) -> JSONResponse:
    """Launch the ML pipeline pytest suite in the background."""
    job_id = f"test-{str(uuid.uuid4())[:8]}"
    _JOBS[job_id] = {"job_id": job_id, "status": "running"}
    _EXECUTOR.submit(_execute_pytest_job, job_id)
    return JSONResponse({"job_id": job_id, "status": "running"}, status_code=202)


async def tests_status(request: Request) -> JSONResponse:
    """Return status and stdout for a background pytest job."""
    job_id = request.path_params["job_id"]
    job = _JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Test job not found."}, status_code=404)
    return JSONResponse(job)


def _compute_distribution_comparison(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    """Compute binned histogram overlay for the first numeric feature."""
    num_cols, _ = get_feature_types(real_df, target_col)
    if not num_cols:
        return {"feature": None, "bins": [], "real_density": [], "synth_density": []}
    col = num_cols[0]
    r_vals = real_df[col].dropna().to_numpy(dtype=float)
    s_vals = synth_df[col].dropna().to_numpy(dtype=float)
    lo = float(min(r_vals.min(), s_vals.min()))
    hi = float(max(r_vals.max(), s_vals.max()))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, 11)
    r_hist, _ = np.histogram(r_vals, bins=edges, density=False)
    s_hist, _ = np.histogram(s_vals, bins=edges, density=False)
    r_norm = (r_hist / max(1, r_hist.sum())).tolist()
    s_norm = (s_hist / max(1, s_hist.sum())).tolist()
    labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(edges) - 1)]
    return {
        "feature": col,
        "bins": labels,
        "real_density": [round(float(x), 4) for x in r_norm],
        "synth_density": [round(float(x), 4) for x in s_norm],
    }


def _safety_verdict(privacy: dict[str, float]) -> dict[str, Any]:
    """Derive a clear human-readable safety verdict from quality & privacy metrics."""
    inv = privacy.get("invalid_record_rate", 0.0)
    exact = privacy.get("exact_real_match_rate", 0.0)
    dcr_ratio = privacy.get("dcr_train_to_test_ratio", 1.0)
    reasons = []
    if inv > 0.05:
        reasons.append(f"High invalid record rate ({inv:.1%})")
    if exact > 0.05:
        reasons.append(f"High exact training match rate ({exact:.1%})")
    if dcr_ratio < 0.70:
        reasons.append(f"Low DCR train/test ratio ({dcr_ratio:.2f}) indicates potential memorization")
    safe = len(reasons) == 0
    return {
        "safe": safe,
        "label": "SAFE TO USE" if safe else "CAUTION",
        "reasons": reasons if reasons else ["Zero/low memorization and valid feature ranges"],
    }


async def studio_upload(request: Request) -> JSONResponse:
    """Upload a CSV file or load a built-in sample dataset for the Synthetic Data Studio."""
    content_type = request.headers.get("content-type", "")
    upload_id = f"ds-{str(uuid.uuid4())[:8]}"
    out_path = UPLOADS_DIR / f"{upload_id}.csv"

    if "multipart/form-data" in content_type:
        form = await request.form()
        file_obj = form.get("file")
        if file_obj is None:
            return JSONResponse({"error": "No 'file' field provided."}, status_code=400)
        raw_bytes = await file_obj.read()
        if len(raw_bytes) > 20 * 1024 * 1024:
            return JSONResponse({"error": "File exceeds 20 MB limit."}, status_code=400)
        out_path.write_bytes(raw_bytes)
        filename = getattr(file_obj, "filename", "uploaded.csv") or "uploaded.csv"
    else:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Provide a CSV file or JSON {sample_dataset}."}, status_code=400)
        sample = body.get("sample_dataset", "breast_cancer")
        if sample not in SUPPORTED_DATASETS:
            return JSONResponse({"error": f"Unknown sample_dataset: {sample}"}, status_code=400)
        df_sample, _ = load_dataset(sample, CONFIG.data_raw_dir)
        df_sample.to_csv(out_path, index=False)
        filename = f"{sample}.csv"

    try:
        df = pd.read_csv(out_path)
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        return JSONResponse({"error": f"Could not parse CSV: {exc}"}, status_code=400)

    if len(df) < 30 or len(df.columns) < 2:
        out_path.unlink(missing_ok=True)
        return JSONResponse(
            {"error": "Dataset must have at least 30 rows and 2 columns."}, status_code=400
        )

    # Identify binary columns suitable for classification target
    binary_cols = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
    default_target = "target" if "target" in binary_cols else (binary_cols[-1] if binary_cols else df.columns[-1])
    pii_scan = scan_dataframe_for_pii(df, target_col=default_target)

    return JSONResponse(
        {
            "upload_id": upload_id,
            "filename": filename,
            "n_rows": int(len(df)),
            "n_cols": int(len(df.columns)),
            "columns": list(df.columns),
            "binary_candidates": binary_cols,
            "default_target": default_target,
            "pii_scan": pii_scan,
            "preview_rows": _df_records(df.head(6)),
        }
    )


def _log_line(job_id: str, msg: str) -> None:
    """Append a timestamped terminal log line to a studio job."""
    ts = time.strftime("%H:%M:%S")
    _JOBS[job_id].setdefault("logs", []).append(f"[{ts}] {msg}")


def _execute_studio_job(job_id: str, params: dict[str, Any]) -> None:
    """Run multi-generator synthetic data generation + 3-level evaluation."""
    try:
        _log_line(
            job_id,
            f"$ scarcitylab-studio --upload {params['upload_id']} --target {params['target_col']} "
            f"--scarcity {int(round(float(params['scarcity_level']) * 100))}% "
            f"--ratio {params['synthetic_ratio']}x --clf {params['classifier']}",
        )
        csv_path = UPLOADS_DIR / f"{params['upload_id']}.csv"
        df = pd.read_csv(csv_path).copy()
        target_col = params["target_col"]

        # Apply PII drop/mask actions before splitting & synthesis
        pii_actions = params.get("pii_actions") or {}
        df, pii_log = apply_pii_actions(df, pii_actions, target_col=target_col)
        for msg in pii_log:
            _log_line(job_id, f"[pii-shield] {msg}")
        _JOBS[job_id]["pii_applied"] = pii_log

        # Normalize binary target to {0, 1} with minority class = 1
        counts = df[target_col].value_counts()
        if len(counts) != 2:
            raise ValueError(f"Target column '{target_col}' must have exactly 2 unique classes.")
        minority_val = counts.index[-1]
        df[target_col] = (df[target_col] == minority_val).astype(int)

        scarcity = float(params["scarcity_level"])
        ratio = float(params["synthetic_ratio"])
        classifier_name = params["classifier"]
        epochs = int(params["epochs"])
        minority_only = bool(params.get("minority_only", False))
        generators: list[str] = params["generators"]

        splits = create_scarcity_splits(
            df,
            target_col=target_col,
            test_size=CONFIG.test_size,
            scarcity_levels=(scarcity,),
            random_seed=CONFIG.random_seed,
        )
        real_raw = splits.subsets[scarcity]
        real_train, test_clean = impute_and_clip_for_generation(
            real_raw, splits.test_df, target_col
        )
        _log_line(
            job_id,
            f"[split] {len(splits.train_pool)} train pool / {len(test_clean)} held-out test | "
            f"scarcity subset = {len(real_train)} rows",
        )

        # Baseline real-only
        _log_line(job_id, f"[baseline] Training {classifier_name} on real-only subset...")
        base_pipe = build_classifier(classifier_name, real_train, target_col, CONFIG.random_seed)
        base_metrics = evaluate_classifier(base_pipe, real_train, test_clean, target_col)
        _log_line(
            job_id,
            f"[baseline] F1={base_metrics['f1']:.4f} | PR-AUC={base_metrics['pr_auc']:.4f} | ROC-AUC={base_metrics['roc_auc']:.4f}",
        )

        _JOBS[job_id]["n_real"] = int(len(real_train))
        _JOBS[job_id]["n_test"] = int(len(test_clean))
        _JOBS[job_id]["baseline"] = base_metrics

        n_synth = max(10, int(round(len(real_train) * ratio)))
        if minority_only:
            n_maj = int((real_train[target_col] == 0).sum())
            n_min = int((real_train[target_col] == 1).sum())
            n_synth = max(10, n_maj - n_min) if n_maj > n_min else n_synth
            _log_line(
                job_id,
                f"[balance] Minority-only mode: generating {n_synth} minority (class=1) rows to balance {n_maj} vs {n_min}",
            )

        results_by_gen: dict[str, Any] = {}

        for gen in generators:
            _JOBS[job_id]["progress"][gen] = "running"
            _log_line(job_id, f"[{gen}] Fitting synthesizer on {len(real_train)} real rows (epochs={epochs})...")
            synth_df = generate_synthetic_data(
                real_train,
                target_col=target_col,
                generator_name=gen,
                num_samples=n_synth,
                epochs=epochs,
                batch_size=CONFIG.batch_size,
                random_seed=CONFIG.random_seed,
                minority_only=minority_only,
            )
            out_csv = STUDIO_OUT_DIR / f"{job_id}_{gen}.csv"
            synth_df.to_csv(out_csv, index=False)
            _log_line(job_id, f"[{gen}] Generated {len(synth_df)} synthetic rows -> {out_csv.name}")

            aug_train = pd.concat([real_train, synth_df], ignore_index=True)
            aug_pipe = build_classifier(classifier_name, aug_train, target_col, CONFIG.random_seed)
            aug_metrics = evaluate_classifier(aug_pipe, aug_train, test_clean, target_col)
            aug_metrics["f1_delta"] = float(aug_metrics["f1"] - base_metrics["f1"])

            fidelity = evaluate_statistical_fidelity(real_train, synth_df, target_col)
            privacy = evaluate_quality_and_privacy(real_train, test_clean, synth_df, target_col)
            safety = _safety_verdict(privacy)
            dist = _compute_distribution_comparison(real_train, synth_df, target_col)
            _log_line(
                job_id,
                f"[{gen}] F1={aug_metrics['f1']:.4f} ({aug_metrics['f1_delta']:+.4f}) | "
                f"KS={fidelity['mean_ks_stat']:.4f} | DCR={privacy['dcr_train_to_test_ratio']:.3f} | {safety['label']}",
            )

            results_by_gen[gen] = {
                "generator": gen,
                "n_synth": int(len(synth_df)),
                "download_url": f"/api/studio/download/{job_id}/{gen}",
                "utility": aug_metrics,
                "fidelity": fidelity,
                "privacy": privacy,
                "safety": safety,
                "distribution": dist,
                "columns": list(synth_df.columns),
                "preview_rows": _df_records(synth_df.head(8)),
            }
            _JOBS[job_id]["results"] = results_by_gen
            _JOBS[job_id]["progress"][gen] = "completed"

        _log_line(job_id, "[done] All selected generators completed and verified.")
        _JOBS[job_id]["status"] = "completed"
    except Exception as exc:
        _log_line(job_id, f"[error] {exc}")
        _JOBS[job_id]["status"] = "failed"
        _JOBS[job_id]["error"] = str(exc)


async def studio_run(request: Request) -> JSONResponse:
    """Start a multi-generator synthetic data studio job."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    upload_id = str(body.get("upload_id", ""))
    csv_path = (UPLOADS_DIR / f"{Path(upload_id).name}.csv").resolve()
    if not upload_id or not csv_path.exists() or csv_path.parent != UPLOADS_DIR.resolve():
        return JSONResponse({"error": "Upload not found. Please upload or load a dataset first."}, status_code=400)

    generators = body.get("generators", ["gaussian_copula", "ctgan"])
    if not isinstance(generators, list) or not generators or any(g not in CONFIG.generators for g in generators):
        return JSONResponse({"error": f"Choose generators from {list(CONFIG.generators)}."}, status_code=400)

    classifier = body.get("classifier", "random_forest")
    if classifier not in CONFIG.classifiers:
        return JSONResponse({"error": f"Unknown classifier: {classifier}"}, status_code=400)

    target_col = str(body.get("target_col", "target"))
    pii_actions = body.get("pii_actions") or {}
    minority_only = bool(body.get("minority_only", False))
    try:
        scarcity = float(body.get("scarcity_level", 0.25))
        ratio = float(body.get("synthetic_ratio", 1.0))
        epochs = int(body.get("epochs", 25))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid numeric parameter."}, status_code=400)

    job_id = f"studio-{str(uuid.uuid4())[:8]}"
    params = {
        "upload_id": Path(upload_id).name,
        "target_col": target_col,
        "generators": generators,
        "classifier": classifier,
        "scarcity_level": scarcity,
        "synthetic_ratio": ratio,
        "epochs": epochs,
        "minority_only": minority_only,
        "pii_actions": pii_actions,
    }
    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "params": params,
        "progress": {g: "pending" for g in generators},
        "logs": [],
        "results": {},
    }
    _EXECUTOR.submit(_execute_studio_job, job_id, params)
    return JSONResponse({"job_id": job_id, "status": "running"}, status_code=202)


async def studio_status(request: Request) -> JSONResponse:
    """Return live progress and results for a studio job."""
    job_id = request.path_params["job_id"]
    job = _JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Studio job not found."}, status_code=404)
    return JSONResponse(job)


async def studio_download(request: Request) -> JSONResponse | FileResponse:
    """Download the generated synthetic CSV for a studio job + generator."""
    job_id = Path(request.path_params["job_id"]).name
    generator = Path(request.path_params["generator"]).name
    csv_path = (STUDIO_OUT_DIR / f"{job_id}_{generator}.csv").resolve()
    if not csv_path.exists() or csv_path.parent != STUDIO_OUT_DIR.resolve():
        return JSONResponse({"error": "Generated CSV not found."}, status_code=404)
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"synthetic_{generator}.csv",
    )


async def studio_audit_report(request: Request) -> JSONResponse | HTMLResponse:
    """Return a printable HTML Privacy & Compliance Audit Certificate for a studio job."""
    job_id = request.path_params["job_id"]
    job = _JOBS.get(job_id)
    if job is None or job.get("status") != "completed":
        return JSONResponse({"error": "Completed studio job not found."}, status_code=404)

    params = job.get("params", {})
    pii_applied = job.get("pii_applied", [])
    baseline_f1 = job.get("baseline", {}).get("f1", 0.0)

    rows_html = ""
    for gen, res in job.get("results", {}).items():
        u = res["utility"]
        f = res["fidelity"]
        p = res["privacy"]
        s = res["safety"]
        rows_html += (
            f"<tr>"
            f"<td><strong>{gen}</strong></td>"
            f"<td>{s['label']}</td>"
            f"<td>{u['f1']:.4f} ({u['f1_delta']:+.4f})</td>"
            f"<td>{f['mean_ks_stat']:.4f}</td>"
            f"<td>{p['invalid_record_rate']:.4f}</td>"
            f"<td>{p['exact_real_match_rate']:.4f}</td>"
            f"<td>{p['dcr_train_to_test_ratio']:.4f}</td>"
            f"</tr>"
        )

    pii_items = "".join(f"<li>{item}</li>" for item in pii_applied) or "<li>No PII transformations required.</li>"
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ScarcityLab Privacy &amp; Utility Audit Certificate — {job_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 40px; color: #111; line-height: 1.5; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #555; font-size: 13px; margin-bottom: 24px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #ccc; padding: 8px 10px; text-align: left; }}
  th {{ background: #f3f2ef; }}
  .box {{ border: 1px solid #ccc; padding: 14px 18px; background: #faf9f7; margin: 16px 0; }}
</style>
</head>
<body>
  <h1>Synthetic Data Privacy &amp; Utility Audit Certificate</h1>
  <div class="meta">Job ID: {job_id} · Generated: {time.strftime("%Y-%m-%d %H:%M:%S")} · Classifier: {params.get("classifier")} · Scarcity: {int(round(float(params.get("scarcity_level", 0.25))*100))}% · Minority-Only: {params.get("minority_only")}</div>
  <div class="box">
    <strong>PII Shield Actions Applied Before Synthesis</strong>
    <ul>{pii_items}</ul>
  </div>
  <p><strong>Real-Only Baseline F1 (Held-Out Test Set, {job.get("n_test")} rows):</strong> {baseline_f1:.4f}</p>
  <table>
    <thead>
      <tr>
        <th>Generator</th><th>Safety Verdict</th><th>F1 (Delta)</th><th>Mean KS</th><th>Invalid Rate</th><th>Exact Match</th><th>DCR Ratio</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <p style="font-size: 12px; color: #555;">Generated by ScarcityLab — Print or Save as PDF (Ctrl/Cmd + P) for compliance &amp; mentor review.</p>
</body>
</html>"""
    return HTMLResponse(
        html,
        headers={"Content-Disposition": f'inline; filename="audit_certificate_{job_id}.html"'},
    )


async def version_info(request: Request) -> JSONResponse:
    """Return application and ML package versions."""
    import importlib.metadata
    pkgs = {}
    for p in ("pandas", "numpy", "scikit-learn", "xgboost", "sdv", "shap", "starlette"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except Exception:
            pkgs[p] = "unknown"
    return JSONResponse({"app": "ScarcityLab", "version": "1.0.0", "python": sys.version.split()[0], "packages": pkgs})


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/version", version_info, methods=["GET"]),
    Route("/api/results/summary", results_summary, methods=["GET"]),
    Route("/api/results/utility", results_utility, methods=["GET"]),
    Route("/api/results/fidelity", results_fidelity, methods=["GET"]),
    Route("/api/results/privacy", results_privacy, methods=["GET"]),
    Route("/api/synthetic/preview", synthetic_preview, methods=["GET"]),
    Route("/api/figures/{filename:str}", get_figure, methods=["GET"]),
    Route("/api/experiments/run", run_experiment_endpoint, methods=["POST"]),
    Route("/api/experiments/status/{job_id:str}", experiment_status, methods=["GET"]),
    Route("/api/tests/run", run_tests_endpoint, methods=["POST"]),
    Route("/api/tests/status/{job_id:str}", tests_status, methods=["GET"]),
    Route("/api/studio/upload", studio_upload, methods=["POST"]),
    Route("/api/studio/run", studio_run, methods=["POST"]),
    Route("/api/studio/status/{job_id:str}", studio_status, methods=["GET"]),
    Route("/api/studio/download/{job_id:str}/{generator:str}", studio_download, methods=["GET"]),
    Route("/api/studio/report/{job_id:str}", studio_audit_report, methods=["GET"]),
    *make_auth_routes(REPO, AUTH_SVC),
    *make_project_routes(REPO),
    *make_dataset_routes(REPO, DATASET_SVC),
    *make_experiment_routes(REPO, EXP_SVC, EXP_WORKER, REPORT_SVC),
    *make_conversation_routes(REPO, ORCHESTRATOR_SVC, TOOLS_SVC, EXP_SVC),
]

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach standard security headers to all HTTP responses."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response


if STATIC_DIR.exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend"))


def _get_cors_origins() -> list[str]:
    raw = os.environ.get("SCARCITYLAB_CORS_ORIGINS", "")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    frontend_url = os.environ.get("SCARCITYLAB_FRONTEND_URL", "").strip().rstrip("/")
    if frontend_url and frontend_url not in origins:
        origins.append(frontend_url)
    return origins


_CORS_ORIGINS = _get_cors_origins()
_MIDDLEWARE: list[Middleware] = []
if _CORS_ORIGINS:
    _MIDDLEWARE.append(
        Middleware(
            CORSMiddleware,
            allow_origins=_CORS_ORIGINS,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    )
_MIDDLEWARE.append(Middleware(SecurityHeadersMiddleware))

app = Starlette(
    debug=False,
    routes=routes,
    middleware=_MIDDLEWARE,
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.server:app",
        host=os.environ.get("SCARCITYLAB_HOST", "127.0.0.1"),
        port=int(os.environ.get("SCARCITYLAB_PORT", "8000")),
        workers=1,
    )
