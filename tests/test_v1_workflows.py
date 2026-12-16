"""Comprehensive unit, integration, and E2E acceptance tests for ScarcityLab v1."""

import io
import json
import time

import numpy as np
import pandas as pd
import pytest

from backend import server
from backend.persistence.database import init_db
from backend.services.recommendation_service import select_candidates
from src.evaluate_fidelity import evaluate_statistical_fidelity
from src.evaluate_privacy import evaluate_quality_and_privacy
from src.evaluate_utility import evaluate_classifier
from src.generators import run_generator_adapter
from src.models import build_classifier
from src.preprocessing import create_auditable_dev_test_split
from tests.test_backend import _asgi_request


@pytest.fixture(autouse=True)
def isolated_v1_db(tmp_path, monkeypatch):
    """Isolate v1 workflow tests from the live results/scarcitylab.db database."""
    db_file = tmp_path / "v1_test.sqlite3"
    init_db(db_file)
    monkeypatch.setattr(server.REPO, "db_path", db_file)
    monkeypatch.setattr(server.DATASET_SVC, "storage_dir", tmp_path / "dataset_versions")
    (tmp_path / "dataset_versions").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(server.EXP_WORKER, "artifacts_dir", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(server.REPORT_SVC, "reports_dir", tmp_path / "reports")
    (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
    server.REPO.ensure_default_project()


def _wait_for_run(run_id: str, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st, _, body = _asgi_request("GET", f"/api/runs/{run_id}/status")
        assert st == 200
        data = json.loads(body)
        if data["run"]["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            return data
        time.sleep(0.2)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout_s}s")


# ---- Unit Tests ----

def test_auditable_split_and_multiclass_utility():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, 150),
        "f2": rng.normal(5, 2, 150),
        "target": [0] * 50 + [1] * 50 + [2] * 50,
    })
    dev_df, test_df, plan = create_auditable_dev_test_split(df, target_col="target", test_size=0.2, random_seed=42)
    assert len(dev_df) == 120
    assert len(test_df) == 30
    assert len(set(plan.dev_indices).intersection(set(plan.test_indices))) == 0
    assert plan.stratified is True

    pipe = build_classifier("random_forest", dev_df, "target", random_seed=42)
    metrics = evaluate_classifier(pipe, dev_df, test_df, "target")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 <= metrics[k] <= 1.0


def test_targetless_fidelity_privacy_and_generator_adapter():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "x1": rng.normal(10, 2, 80),
        "x2": rng.uniform(0, 1, 80),
        "cat": rng.choice(["A", "B", "C"], size=80),
    })
    dev_df, test_df, plan = create_auditable_dev_test_split(df, target_col=None, test_size=0.25, random_seed=7)
    assert plan.stratified is False

    res = run_generator_adapter(
        train_df=dev_df,
        target_col=None,
        generator_name="gaussian_copula",
        num_samples=120,
        random_seed=7,
    )
    assert res.record_count == 120
    assert len(res.synthetic_df) == 120
    assert not res.errors

    fid = evaluate_statistical_fidelity(dev_df, res.synthetic_df, target_col=None, include_feature_details=True)
    assert "mean_ks_stat" in fid
    assert "feature_level_summary" in fid and len(fid["feature_level_summary"]) == 3

    priv = evaluate_quality_and_privacy(dev_df, test_df, res.synthetic_df, target_col=None)
    assert priv["total_synth_records"] == 120
    assert priv["valid_record_count"] + priv["invalid_record_count"] == 120


def test_deterministic_selection_rejects_failing_candidates():
    jobs = [
        {"id": "j0", "scarcity_level": 0.25, "repetition_index": 0, "generator_name": None, "synthetic_ratio": None, "classifier_name": "random_forest", "status": "COMPLETED"},
        {"id": "j1", "scarcity_level": 0.25, "repetition_index": 0, "generator_name": "ctgan", "synthetic_ratio": 1.0, "classifier_name": "random_forest", "status": "COMPLETED"},
    ]
    metrics = [
        {"run_job_id": "j0", "evaluation_split": "validation", "metric_name": "f1", "metric_value": 0.70},
        {"run_job_id": "j1", "evaluation_split": "validation", "metric_name": "f1", "metric_value": 0.85},
    ]
    diagnostics = [
        {"run_job_id": "j1", "dimension": "quality", "value": {"invalid_record_rate": 0.40, "synth_internal_dup_rate": 0.0}},
        {"run_job_id": "j1", "dimension": "privacy", "value": {"exact_real_match_rate": 0.0, "dcr_train_to_test_ratio": 1.0}},
    ]
    sel = select_candidates({}, jobs, metrics, diagnostics, mode="augmentation", has_target=True, primary_metric="f1")
    assert sel["selected_candidate"] is None
    assert "No candidate currently meets" in sel["explanation"]


# ---- End-to-End Acceptance Workflows ----

def test_workflow_a_augmentation_lab_e2e():
    """Workflow A: Augmentation Lab with 3 generators, 3 classifiers, 2 availabilities, 2 ratios."""
    _, _, p_body = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "WF-A Project"}).encode("utf-8"))
    pid = json.loads(p_body)["project"]["id"]

    st_ds, _, ds_body = _asgi_request("POST", "/api/datasets/samples/breast_cancer", f"project_id={pid}")
    assert st_ds == 201
    ver_id = json.loads(ds_body)["version"]["id"]

    exp_payload = {
        "project_id": pid,
        "dataset_version_id": ver_id,
        "mode": "augmentation",
        "name": "WF-A Augmentation E2E",
        "target_column": "target",
        "positive_class": "1",
        "scarcity_levels": [0.25, 0.50],
        "generators": ["gaussian_copula", "ctgan", "tvae"],
        "synthetic_ratios": [0.5, 1.0],
        "classifiers": ["logistic_regression", "random_forest", "xgboost"],
        "repetitions": 1,
        "epochs": 5,
        "primary_metric": "f1",
    }
    st_exp, _, exp_body = _asgi_request("POST", "/api/experiments", body=json.dumps(exp_payload).encode("utf-8"))
    assert st_exp == 201
    exp_id = json.loads(exp_body)["experiment"]["id"]

    st_run, _, run_body = _asgi_request("POST", f"/api/experiments/{exp_id}/runs")
    assert st_run == 202
    run_id = json.loads(run_body)["run"]["id"]

    final = _wait_for_run(run_id, timeout_s=90.0)
    assert final["run"]["status"] == "COMPLETED"

    st_res, _, res_body = _asgi_request("GET", f"/api/runs/{run_id}/results")
    assert st_res == 200
    res = json.loads(res_body)
    assert res["mode"] == "augmentation"
    assert len(res["utility_rows"]) > 0
    assert res["selection"] is not None
    assert len(res["final_test_metrics"]) >= 1

    # Verify HTML report
    st_rep, _, rep_body = _asgi_request("POST", f"/api/runs/{run_id}/reports")
    assert st_rep == 201
    rep_id = json.loads(rep_body)["report"]["id"]
    st_dl, _, dl_body = _asgi_request("GET", f"/api/reports/{rep_id}/download")
    assert st_dl == 200
    assert b"15. Final Held-Out Test Evaluation" in dl_body

    # Verify CSV & Parquet export
    st_csv, _, csv_bytes = _asgi_request("GET", f"/api/runs/{run_id}/export", "format=csv")
    assert st_csv == 200
    df_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(df_csv) > 0

    st_pq, _, pq_bytes = _asgi_request("GET", f"/api/runs/{run_id}/export", "format=parquet")
    assert st_pq == 200
    df_pq = pd.read_parquet(io.BytesIO(pq_bytes))
    assert len(df_pq) == len(df_csv)


def test_workflow_b_standalone_studio_with_target_tstr():
    """Workflow B: Standalone Studio with target, fixed requested_rows=200, TSTR & exact export."""
    _, _, p_body = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "WF-B Project"}).encode("utf-8"))
    pid = json.loads(p_body)["project"]["id"]
    _, _, ds_body = _asgi_request("POST", "/api/datasets/samples/breast_cancer", f"project_id={pid}")
    ver_id = json.loads(ds_body)["version"]["id"]

    exp_payload = {
        "project_id": pid,
        "dataset_version_id": ver_id,
        "mode": "standalone",
        "name": "WF-B Standalone TSTR",
        "target_column": "target",
        "positive_class": "1",
        "requested_rows": 200,
        "generators": ["gaussian_copula", "tvae"],
        "classifiers": ["logistic_regression", "random_forest", "xgboost"],
        "repetitions": 1,
        "epochs": 5,
    }
    st_exp, _, exp_body = _asgi_request("POST", "/api/experiments", body=json.dumps(exp_payload).encode("utf-8"))
    assert st_exp == 201
    exp_id = json.loads(exp_body)["experiment"]["id"]

    _, _, run_body = _asgi_request("POST", f"/api/experiments/{exp_id}/runs")
    run_id = json.loads(run_body)["run"]["id"]
    final = _wait_for_run(run_id, timeout_s=60.0)
    assert final["run"]["status"] == "COMPLETED"

    _, _, res_body = _asgi_request("GET", f"/api/runs/{run_id}/results")
    res = json.loads(res_body)
    assert res["mode"] == "standalone"
    assert res["has_target"] is True
    assert res["selection"] is not None
    assert len(res["final_test_metrics"]) >= 1

    st_csv, _, csv_bytes = _asgi_request("GET", f"/api/runs/{run_id}/export", "format=csv")
    assert st_csv == 200
    df_out = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(df_out) == 200


def test_workflow_c_standalone_studio_without_target():
    """Workflow C: Standalone Studio without target column."""
    _, _, p_body = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "WF-C Project"}).encode("utf-8"))
    pid = json.loads(p_body)["project"]["id"]

    rng = np.random.default_rng(11)
    unlabeled_df = pd.DataFrame({
        "age": rng.integers(20, 70, size=60),
        "income": rng.normal(50000, 12000, size=60).round(2),
        "segment": rng.choice(["retail", "enterprise", "smb"], size=60),
    })
    csv_bytes = unlabeled_df.to_csv(index=False).encode("utf-8")
    res_up = server.DATASET_SVC.register_csv_bytes(csv_bytes, "unlabeled.csv", project_id=pid)
    ver_id = res_up["version"]["id"]

    exp_payload = {
        "project_id": pid,
        "dataset_version_id": ver_id,
        "mode": "standalone",
        "name": "WF-C Targetless Standalone",
        "target_column": None,
        "requested_rows": 150,
        "generators": ["gaussian_copula"],
        "repetitions": 1,
    }
    st_exp, _, exp_body = _asgi_request("POST", "/api/experiments", body=json.dumps(exp_payload).encode("utf-8"))
    assert st_exp == 201
    exp_id = json.loads(exp_body)["experiment"]["id"]

    _, _, run_body = _asgi_request("POST", f"/api/experiments/{exp_id}/runs")
    run_id = json.loads(run_body)["run"]["id"]
    final = _wait_for_run(run_id, timeout_s=40.0)
    assert final["run"]["status"] == "COMPLETED"

    _, _, res_body = _asgi_request("GET", f"/api/runs/{run_id}/results")
    res = json.loads(res_body)
    assert res["has_target"] is False
    assert res["recommendation"]["utility_verdict"] == "UNAVAILABLE (NO TARGET)"
    assert len(res["diagnostics"]) >= 3

    st_csv, _, out_bytes = _asgi_request("GET", f"/api/runs/{run_id}/export", "format=csv")
    assert st_csv == 200
    assert len(pd.read_csv(io.BytesIO(out_bytes))) == 150


def test_workflow_d_failure_handling():
    """Workflow D: Graceful failure handling for invalid inputs, tiny data, and bad exports."""
    _, _, p_body = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "WF-D Project"}).encode("utf-8"))
    pid = json.loads(p_body)["project"]["id"]

    # 1. Unsupported format
    with pytest.raises(Exception) as exc1:
        server.DATASET_SVC.register_csv_bytes(b"a,b\n1,2\n", "bad.xlsx", project_id=pid)
    assert "csv" in str(exc1.value).lower()

    # 2. Tiny dataset (<30 rows)
    with pytest.raises(Exception) as exc2:
        server.DATASET_SVC.register_csv_bytes(b"a,b\n1,2\n3,4\n", "tiny.csv", project_id=pid)
    assert "30 rows" in str(exc2.value)

    # 3. Missing target in Augmentation Lab
    _, _, ds_body = _asgi_request("POST", "/api/datasets/samples/breast_cancer", f"project_id={pid}")
    ver_id = json.loads(ds_body)["version"]["id"]
    st_bad, _, _ = _asgi_request(
        "POST",
        "/api/experiments/validate",
        body=json.dumps({"dataset_version_id": ver_id, "mode": "augmentation", "name": "Bad", "target_column": ""}).encode("utf-8"),
    )
    assert st_bad == 400

    # 4. SMOTE without target in Standalone Studio
    st_smote, _, _ = _asgi_request(
        "POST",
        "/api/experiments/validate",
        body=json.dumps({
            "dataset_version_id": ver_id,
            "mode": "standalone",
            "name": "Bad SMOTE",
            "target_column": None,
            "generators": ["smote"],
            "requested_rows": 100,
        }).encode("utf-8"),
    )
    assert st_smote == 400

    # 5. Invalid export run ID
    st_exp404, _, _ = _asgi_request("GET", "/api/runs/run-doesnotexist/export")
    assert st_exp404 == 404
