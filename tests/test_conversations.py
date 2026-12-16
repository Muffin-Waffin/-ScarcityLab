"""Tests for ScarcityLab 2.0 Conversational Research Workbench, tools, approvals, and ownership."""

import json
import time

import pytest

from backend import server
from backend.persistence.database import init_db
from backend.server import REPO, TOOLS_SVC
from backend.services.tools_service import ToolAccessError
from tests.test_backend import _asgi_request


@pytest.fixture(autouse=True)
def isolated_conv_db(tmp_path, monkeypatch):
    """Isolate conversation tests from the live results/scarcitylab.sqlite3 database."""
    db_file = tmp_path / "conv_test.sqlite3"
    init_db(db_file)
    monkeypatch.setattr(server.REPO, "db_path", db_file)
    monkeypatch.setattr(server.DATASET_SVC, "storage_dir", tmp_path / "dataset_versions")
    (tmp_path / "dataset_versions").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(server.EXP_WORKER, "artifacts_dir", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    server.REPO.ensure_default_project()


def test_conversation_crud_and_persistence():
    p_status, _, p_body = _asgi_request(
        "POST", "/api/projects", body=json.dumps({"name": "Conv Test Project"}).encode("utf-8")
    )
    assert p_status == 201
    pid = json.loads(p_body)["project"]["id"]

    c_status, _, c_body = _asgi_request(
        "POST", "/api/conversations", body=json.dumps({"project_id": pid, "title": "Initial Session"}).encode("utf-8")
    )
    assert c_status == 201
    cid = json.loads(c_body)["conversation"]["id"]

    r_status, _, r_body = _asgi_request(
        "PATCH", f"/api/conversations/{cid}", body=json.dumps({"title": "Renamed Session"}).encode("utf-8")
    )
    assert r_status == 200
    assert json.loads(r_body)["conversation"]["title"] == "Renamed Session"

    g_status, _, g_body = _asgi_request("GET", f"/api/conversations/{cid}")
    assert g_status == 200
    assert json.loads(g_body)["conversation"]["title"] == "Renamed Session"

    d_status, _, _ = _asgi_request("DELETE", f"/api/conversations/{cid}")
    assert d_status == 200


def test_empty_project_cannot_invent_results():
    _, _, p_body = _asgi_request(
        "POST", "/api/projects", body=json.dumps({"name": "Empty Project"}).encode("utf-8")
    )
    pid = json.loads(p_body)["project"]["id"]
    _, _, c_body = _asgi_request(
        "POST", "/api/conversations", body=json.dumps({"project_id": pid}).encode("utf-8")
    )
    cid = json.loads(c_body)["conversation"]["id"]

    m_status, _, m_body = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps({"content": "Which method performed best?"}).encode("utf-8"),
    )
    assert m_status == 201
    reply = json.loads(m_body)["assistant_message"]["content"]
    assert "no completed experiment runs" in reply.lower()


def test_project_ownership_enforcement():
    _, _, p1 = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "Proj A"}).encode("utf-8"))
    _, _, p2 = _asgi_request("POST", "/api/projects", body=json.dumps({"name": "Proj B"}).encode("utf-8"))
    pid1 = json.loads(p1)["project"]["id"]
    pid2 = json.loads(p2)["project"]["id"]

    _, _, ds_body = _asgi_request("POST", f"/api/datasets/samples/breast_cancer", f"project_id={pid1}")
    ver_id = json.loads(ds_body)["version"]["id"]

    with pytest.raises(ToolAccessError) as exc:
        TOOLS_SVC.profile_dataset(pid2, ver_id)
    assert exc.value.code == "UNAUTHORIZED_PROJECT_ACCESS"


def test_conversational_end_to_end_flows_and_approval_gate():
    _, _, p_body = _asgi_request(
        "POST", "/api/projects", body=json.dumps({"name": "E2E Conv Project"}).encode("utf-8")
    )
    pid = json.loads(p_body)["project"]["id"]
    _, _, ds_body = _asgi_request("POST", "/api/datasets/samples/breast_cancer", f"project_id={pid}")
    ver_id = json.loads(ds_body)["version"]["id"]

    _, _, c_body = _asgi_request(
        "POST", "/api/conversations", body=json.dumps({"project_id": pid}).encode("utf-8")
    )
    cid = json.loads(c_body)["conversation"]["id"]

    # Flow 1: Dataset Analysis
    s1, _, b1 = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps(
            {"content": "Analyse my uploaded dataset and identify potential data-quality issues.", "attached_version_id": ver_id}
        ).encode("utf-8"),
    )
    assert s1 == 201
    d1 = json.loads(b1)
    assert "569 rows" in d1["assistant_message"]["content"]
    assert d1["assistant_message"]["artifacts"][0]["type"] == "dataset_profile"

    # Flow 2: Experiment Creation + Approval Gate
    s2, _, b2 = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps(
            {"content": "Compare Gaussian Copula and SMOTE using 25% of my available training data with logistic regression."}
        ).encode("utf-8"),
    )
    assert s2 == 201
    d2 = json.loads(b2)
    exp_art = d2["assistant_message"]["artifacts"][0]
    assert exp_art["type"] == "experiment_config"
    assert exp_art["status"] == "PENDING"
    exp_id = exp_art["experiment_id"]
    appr_id = exp_art["approval_id"]

    # Attempting to start without approval MUST fail
    with pytest.raises(ToolAccessError) as exc:
        TOOLS_SVC.start_experiment(pid, exp_id, approval_id=None)
    assert exc.value.code == "APPROVAL_REQUIRED"

    # Approve via API with 1 repetition for fast E2E execution
    a_status, _, a_body = _asgi_request(
        "POST",
        f"/api/approvals/{appr_id}/approve",
        body=json.dumps(
            {
                "updated_config": {
                    "generators": ["gaussian_copula"],
                    "scarcity_levels": [0.25],
                    "synthetic_ratios": [1.0],
                    "classifiers": ["logistic_regression"],
                    "repetitions": 1,
                }
            }
        ).encode("utf-8"),
    )
    assert a_status == 202
    run_id = json.loads(a_body)["run"]["id"]

    for _ in range(80):
        _, _, st_body = _asgi_request("GET", f"/api/runs/{run_id}/status")
        if json.loads(st_body)["run"]["status"] == "COMPLETED":
            break
        time.sleep(0.15)

    # Flow 3 & 4: Result Interpretation & Challenge
    s3, _, b3 = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps({"content": "Which method performed best?"}).encode("utf-8"),
    )
    assert s3 == 201
    assert "Observed Experimental Results" in json.loads(b3)["assistant_message"]["content"]

    s4, _, b4 = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps({"content": "Are we sure Gaussian Copula is better?"}).encode("utf-8"),
    )
    assert s4 == 201
    assert "Strength of Evidence" in json.loads(b4)["assistant_message"]["content"]

    # Flow 5: Report Generation
    s5, _, b5 = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages",
        body=json.dumps({"content": "Prepare a full research report for this experiment."}).encode("utf-8"),
    )
    assert s5 == 201
    assert json.loads(b5)["assistant_message"]["artifacts"][0]["type"] == "research_report"

    # SSE Stream endpoint check
    st_status, st_headers, st_body = _asgi_request(
        "POST",
        f"/api/conversations/{cid}/messages/stream",
        body=json.dumps({"content": "Show privacy diagnostics."}).encode("utf-8"),
    )
    assert st_status == 200
    assert "text/event-stream" in st_headers.get("content-type", "")
    assert b"event: delta" in st_body and b"event: done" in st_body


def test_gemini_block_content_extraction():
    from backend.services.langgraph_agent import _extract_text_content

    raw = [{"type": "text", "text": "Synthetic data helps at 10% scarcity."}]
    assert _extract_text_content(raw) == "Synthetic data helps at 10% scarcity."
    assert _extract_text_content("Plain text") == "Plain text"
