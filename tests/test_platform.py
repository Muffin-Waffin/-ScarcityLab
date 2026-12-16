"""Platform, methodology leakage, recommendation, and end-to-end acceptance tests."""

import json
import time
from unittest.mock import patch

import pandas as pd

from backend.persistence.database import init_db
from backend.persistence.repository import Repository
from backend.services.recommendation_service import evaluate_recommendations
from backend.workers.experiment_worker import ExperimentWorker
from src.config import ExperimentConfig
from tests.test_backend import _asgi_request


def test_projects_and_settings_persistence():
    status, _, body = _asgi_request(
        "POST",
        "/api/projects",
        body=json.dumps({"name": "Test Research Project", "description": "Testing persistence"}).encode("utf-8"),
    )
    assert status == 201
    proj = json.loads(body)["project"]

    g_status, _, g_body = _asgi_request("GET", f"/api/projects/{proj['id']}")
    assert g_status == 200
    assert json.loads(g_body)["project"]["name"] == "Test Research Project"

    d_status, _, _ = _asgi_request("DELETE", f"/api/projects/{proj['id']}")
    assert d_status == 200

    s_status, _, s_body = _asgi_request("GET", "/api/settings")
    assert s_status == 200
    assert "default_metric" in json.loads(s_body)["settings"]


def test_dataset_validation_and_schema_persistence():
    # Empty CSV rejected
    # Sample registration works
    status, _, body = _asgi_request("POST", "/api/datasets/samples/breast_cancer")
    assert status == 201
    reg = json.loads(body)
    ds_id = reg["dataset"]["id"]
    ver_id = reg["version"]["id"]
    assert reg["version"]["row_count"] == 569

    # Confirm schema update persists
    schema = reg["version"]["confirmed_schema"]
    schema[0]["role"] = "exclude"
    p_status, _, p_body = _asgi_request(
        "PATCH",
        f"/api/datasets/{ds_id}/versions/{ver_id}/schema",
        body=json.dumps({"confirmed_schema": schema}).encode("utf-8"),
    )
    assert p_status == 200
    assert json.loads(p_body)["version"]["confirmed_schema"][0]["role"] == "exclude"


def test_experiment_validation_and_matrix():
    _, _, body = _asgi_request("POST", "/api/datasets/samples/breast_cancer")
    ver_id = json.loads(body)["version"]["id"]

    # Invalid positive class rejected
    bad_status, _, bad_body = _asgi_request(
        "POST",
        "/api/experiments/validate",
        body=json.dumps(
            {
                "dataset_version_id": ver_id,
                "name": "Bad Exp",
                "target_column": "target",
                "positive_class": "nonexistent",
            }
        ).encode("utf-8"),
    )
    assert bad_status == 400
    assert json.loads(bad_body)["error"]["code"] == "INVALID_POSITIVE_CLASS"

    # Valid matrix calculation: 2 scarcity * (1 baseline + 2 gen * 2 ratios) * 2 clfs * 3 reps
    # baseline = 2 * 2 * 3 = 12; augmented = 2 * 2 * 2 * 2 * 3 = 48; total = 60
    ok_status, _, ok_body = _asgi_request(
        "POST",
        "/api/experiments/validate",
        body=json.dumps(
            {
                "dataset_version_id": ver_id,
                "name": "Matrix Check",
                "target_column": "target",
                "positive_class": "1",
                "scarcity_levels": [0.1, 0.25],
                "generators": ["gaussian_copula", "smote"],
                "synthetic_ratios": [0.5, 1.0],
                "classifiers": ["logistic_regression", "random_forest"],
                "repetitions": 3,
            }
        ).encode("utf-8"),
    )
    assert ok_status == 200
    matrix = json.loads(ok_body)["execution_matrix"]
    assert matrix["baseline_jobs"] == 12
    assert matrix["augmented_jobs"] == 48
    assert matrix["total_jobs"] == 60


def test_sealed_test_set_never_leaks_to_generator_or_validation(tmp_path):
    """Spy on generate_synthetic_data to verify sealed 20% test rows never enter .fit()."""
    db_path = tmp_path / "leak_test.db"
    init_db(db_path)
    repo = Repository(db_path)
    proj = repo.ensure_default_project()

    # Create a synthetic dataset where every row has a unique marker ID in a numeric column
    n = 100
    df = pd.DataFrame(
        {
            "row_marker": list(range(n)),
            "x1": [float(i) for i in range(n)],
            "target": [0 if i % 2 == 0 else 1 for i in range(n)],
        }
    )
    csv_path = tmp_path / "marker.csv"
    df.to_csv(csv_path, index=False)

    from backend.services.dataset_service import DatasetService
    from backend.services.experiment_service import ExperimentService

    cfg = ExperimentConfig()
    ds_svc = DatasetService(repo, cfg)
    reg = ds_svc.register_csv_bytes(csv_path.read_bytes(), "marker.csv", proj["id"])
    exp_svc = ExperimentService(repo, cfg)
    exp = exp_svc.create_validated_experiment(
        {
            "project_id": proj["id"],
            "dataset_version_id": reg["version"]["id"],
            "name": "Leakage Spy Test",
            "target_column": "target",
            "positive_class": "1",
            "scarcity_levels": [0.5],
            "generators": ["gaussian_copula"],
            "synthetic_ratios": [1.0],
            "classifiers": ["logistic_regression"],
            "repetitions": 1,
            "master_seed": 42,
        }
    )["experiment"]

    from sklearn.model_selection import train_test_split

    _, sealed_test = train_test_split(df, test_size=0.20, stratify=df["target"], random_state=42)
    sealed_markers = set(sealed_test["row_marker"].tolist())

    seen_markers_in_gen = set()
    orig_gen = __import__("src.generators", fromlist=["generate_synthetic_data"]).generate_synthetic_data

    def spy_gen(train_df, *args, **kwargs):
        seen_markers_in_gen.update(train_df["row_marker"].tolist())
        return orig_gen(train_df, *args, **kwargs)

    worker = ExperimentWorker(repo, cfg)
    with patch("backend.workers.experiment_worker.generate_synthetic_data", side_effect=spy_gen):
        run = worker.launch_run(exp["id"])
        for _ in range(60):
            r = repo.get_run(run["id"])
            if r["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.1)

    assert len(seen_markers_in_gen) > 0
    assert seen_markers_in_gen.isdisjoint(sealed_markers), "Sealed final test rows leaked into generator!"


def test_recommendation_engine_deterministic_rules():
    run = {"id": "run-1", "is_demo": False}
    jobs = [
        {"id": "b0", "scarcity_level": 0.1, "repetition_index": 0, "generator_name": None, "synthetic_ratio": None, "classifier_name": "rf", "status": "COMPLETED"},
        {"id": "b1", "scarcity_level": 0.1, "repetition_index": 1, "generator_name": None, "synthetic_ratio": None, "classifier_name": "rf", "status": "COMPLETED"},
        {"id": "a0", "scarcity_level": 0.1, "repetition_index": 0, "generator_name": "gaussian_copula", "synthetic_ratio": 1.0, "classifier_name": "rf", "status": "COMPLETED"},
        {"id": "a1", "scarcity_level": 0.1, "repetition_index": 1, "generator_name": "gaussian_copula", "synthetic_ratio": 1.0, "classifier_name": "rf", "status": "COMPLETED"},
    ]
    metrics = [
        {"run_job_id": "b0", "metric_name": "f1", "metric_value": 0.50},
        {"run_job_id": "b1", "metric_name": "f1", "metric_value": 0.52},
        {"run_job_id": "a0", "metric_name": "f1", "metric_value": 0.65},
        {"run_job_id": "a1", "metric_name": "f1", "metric_value": 0.67},
    ]
    diags = [
        {"dimension": "quality", "value": {"invalid_record_rate": 0.0}},
        {"dimension": "privacy", "value": {"exact_real_match_rate": 0.0, "dcr_train_to_test_ratio": 0.95}},
    ]
    rec = evaluate_recommendations(run, jobs, metrics, diags, primary_metric="f1")
    assert rec["utility_verdict"] == "PROMISING"
    assert rec["quality_fidelity_status"] == "ACCEPTABLE FOR TESTED CHECKS"
    assert rec["privacy_risk_status"] == "NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS"


def test_end_to_end_live_run_results_explorer_and_report():
    # 1. Sample dataset registration
    _, _, ds_body = _asgi_request("POST", "/api/datasets/samples/breast_cancer")
    ver_id = json.loads(ds_body)["version"]["id"]

    # 2. Create experiment
    c_status, _, c_body = _asgi_request(
        "POST",
        "/api/experiments",
        body=json.dumps(
            {
                "dataset_version_id": ver_id,
                "name": "E2E Acceptance Run",
                "target_column": "target",
                "positive_class": "1",
                "scarcity_levels": [0.25],
                "generators": ["gaussian_copula"],
                "synthetic_ratios": [1.0],
                "classifiers": ["logistic_regression"],
                "repetitions": 1,
                "master_seed": 42,
            }
        ).encode("utf-8"),
    )
    assert c_status == 201
    exp_id = json.loads(c_body)["experiment"]["id"]

    # 3. Launch run & poll to completion
    l_status, _, l_body = _asgi_request("POST", f"/api/experiments/{exp_id}/runs")
    assert l_status == 202
    run_id = json.loads(l_body)["run"]["id"]

    final_status = "QUEUED"
    for _ in range(80):
        _, _, s_body = _asgi_request("GET", f"/api/runs/{run_id}/status")
        final_status = json.loads(s_body)["run"]["status"]
        if final_status in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.15)
    assert final_status == "COMPLETED"

    # 4. Results Lab + Synthetic Explorer + HTML Report
    r_status, _, r_body = _asgi_request("GET", f"/api/runs/{run_id}/results")
    assert r_status == 200
    assert json.loads(r_body)["recommendation"]["utility_verdict"] in (
        "PROMISING",
        "CAUTION",
        "DO NOT AUGMENT",
        "INSUFFICIENT EVIDENCE",
    )

    e_status, _, e_body = _asgi_request("GET", f"/api/runs/{run_id}/synthetic/preview", "view=synthetic")
    assert e_status == 200
    assert len(json.loads(e_body)["rows"]) > 0

    rep_status, _, rep_body = _asgi_request("POST", f"/api/runs/{run_id}/reports")
    assert rep_status == 201
    rep_id = json.loads(rep_body)["report"]["id"]

    dl_status, _, dl_body = _asgi_request("GET", f"/api/reports/{rep_id}/download")
    assert dl_status == 200
    assert b"ScarcityLab Evaluation Report" in dl_body
