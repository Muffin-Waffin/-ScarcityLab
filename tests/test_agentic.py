"""Tests for the LangGraph StateGraph, SQLiteCheckpointSaver, interrupt/resume approval, and typed tools."""

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from backend.persistence.database import get_connection, init_db
from backend.persistence.repository import Repository
from backend.services.dataset_service import DatasetService
from backend.services.experiment_service import ExperimentService, ExperimentValidationError
from backend.services.langgraph_agent import resume_langgraph_approval, run_langgraph_turn
from backend.services.langgraph_checkpointer import SQLiteCheckpointSaver
from backend.services.report_service import ReportService
from backend.services.tools_service import ResearchTools, ToolAccessError
from backend.workers.experiment_worker import ExperimentWorker
from src.config import ExperimentConfig


class _ScriptedToolLLM:
    """Minimal LangChain-compatible scripted model for deterministic StateGraph tests."""

    def __init__(self, script_fn) -> None:
        self._script_fn = script_fn

    def bind_tools(self, tools: list[Any]) -> "_ScriptedToolLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        return self._script_fn(messages)


def _setup_env(tmp_path: Path):
    db_path = tmp_path / "agentic_test.sqlite3"
    init_db(db_path)
    cfg = ExperimentConfig(
        results_dir=tmp_path / "results",
        project_root=Path("/Users/xon/minor"),
    )
    repo = Repository(db_path)
    proj = repo.ensure_default_project()
    ds_svc = DatasetService(repo, cfg)
    exp_svc = ExperimentService(repo, cfg)
    worker = ExperimentWorker(repo, cfg)
    rep_svc = ReportService(repo, cfg)
    tools = ResearchTools(repo, ds_svc, exp_svc, worker, rep_svc)
    return db_path, repo, proj, ds_svc, tools


def test_sqlite_checkpointer_survives_restart(tmp_path: Path):
    db_path = tmp_path / "ckpt.sqlite3"
    init_db(db_path)

    saver1 = SQLiteCheckpointSaver(db_path=db_path)
    cfg = {"configurable": {"thread_id": "conv-restart-1", "checkpoint_ns": ""}}
    ckpt = {
        "v": 1,
        "id": "ckpt-001",
        "ts": "2026-12-16T00:00:00Z",
        "channel_values": {"project_id": "proj-1", "step_count": 2},
        "channel_versions": {},
        "versions_seen": {},
    }
    saver1.put(cfg, ckpt, {"source": "loop", "step": 1}, {})
    saver1.put_writes({"configurable": {"thread_id": "conv-restart-1", "checkpoint_ns": "", "checkpoint_id": "ckpt-001"}}, [("messages", "hello")], "task-1")

    # Simulate restart by instantiating a brand new saver on the same SQLite DB
    saver2 = SQLiteCheckpointSaver(db_path=db_path)
    loaded = saver2.get_tuple({"configurable": {"thread_id": "conv-restart-1"}})
    assert loaded is not None
    assert loaded.checkpoint["id"] == "ckpt-001"
    assert loaded.checkpoint["channel_values"]["project_id"] == "proj-1"
    assert len(loaded.pending_writes) == 1


def test_langgraph_vertical_slice_interrupt_and_resume(tmp_path: Path):
    db_path, repo, proj, ds_svc, tools = _setup_env(tmp_path)
    reg = ds_svc.register_sample("breast_cancer", proj["id"])
    ver_id = reg["version"]["id"]
    conv = repo.create_conversation(proj["id"], "Agentic Vertical Slice")
    repo.update_conversation(conv["id"], active_dataset_id=reg["dataset"]["id"], active_version_id=ver_id)
    conv = repo.get_conversation(conv["id"])

    call_idx = {"n": 0}
    created_exp_id = {"id": None}

    def scripted_agent(messages: list[Any]) -> AIMessage:
        call_idx["n"] += 1
        step = call_idx["n"]
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-1", "name": "profile_dataset", "args": {"version_id": ver_id}},
                    {"id": "tc-2", "name": "analyse_class_balance", "args": {"version_id": ver_id}},
                    {"id": "tc-3", "name": "scan_dataset_for_pii", "args": {"version_id": ver_id}},
                ],
            )
        if step == 2:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc-4",
                        "name": "create_experiment_draft",
                        "args": {
                            "dataset_version_id": ver_id,
                            "name": "Agentic Breast Cancer Study",
                            "target_column": "target",
                            "positive_class": "1",
                            "scarcity_levels": [0.25],
                            "generators": ["gaussian_copula"],
                            "synthetic_ratios": [1.0],
                            "classifiers": ["logistic_regression"],
                            "repetitions": 1,
                        },
                    }
                ],
            )
        if step == 3:
            exps = repo.list_experiments(proj["id"])
            created_exp_id["id"] = exps[0]["id"]
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-5", "name": "start_experiment", "args": {"experiment_id": exps[0]["id"]}}
                ],
            )
        return AIMessage(content="Observed: experiment launched and running in background.")

    llm = _ScriptedToolLLM(scripted_agent)
    res = run_langgraph_turn(
        repo=repo,
        tools_svc=tools,
        conversation=conv,
        history_messages=[],
        user_text="Analyse my dataset and run a scarcity experiment.",
        llm_override=llm,
    )
    assert res is not None
    assert res["interrupted"] is True
    assert len(repo.list_runs()) == 0  # Nothing executed before approval

    # Approve the pending approval event and resume the paused LangGraph thread
    exp_id = created_exp_id["id"]
    assert exp_id is not None
    # Find the pending approval created by create_experiment_draft
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT id FROM approval_events WHERE experiment_id = ? ORDER BY created_at DESC LIMIT 1", (exp_id,)).fetchone()
        appr_id = row["id"]
    repo.resolve_approval_event(appr_id, "APPROVED")

    resumed = resume_langgraph_approval(
        repo=repo,
        tools_svc=tools,
        conversation=repo.get_conversation(conv["id"]),
        decision="approved",
        approval_id=appr_id,
        llm_override=llm,
    )
    assert resumed is not None
    assert "launched" in resumed["reply"].lower()
    runs = repo.list_runs(exp_id)
    assert len(runs) == 1


def test_tools_ownership_and_validation_rejection(tmp_path: Path):
    _, repo, proj, ds_svc, tools = _setup_env(tmp_path)
    other_proj = repo.create_project("Other Project", "")
    reg = ds_svc.register_sample("breast_cancer", proj["id"])
    ver_id = reg["version"]["id"]

    # Cross-project dataset access must be rejected
    with pytest.raises(ToolAccessError) as exc:
        tools.profile_dataset(other_proj["id"], ver_id)
    assert exc.value.code == "UNAUTHORIZED_PROJECT_ACCESS"

    # Invalid scarcity level must be rejected rather than silently modified
    with pytest.raises(ExperimentValidationError):
        tools.validate_experiment_configuration(
            proj["id"],
            {
                "dataset_version_id": ver_id,
                "name": "Bad Scarcity",
                "target_column": "target",
                "positive_class": "1",
                "scarcity_levels": [1.5],
                "generators": ["gaussian_copula"],
                "synthetic_ratios": [1.0],
                "classifiers": ["logistic_regression"],
            },
        )


def test_profiling_consistency_identifier_exclusion_and_suitability(tmp_path: Path):
    import pandas as pd

    _, repo, proj, ds_svc, tools = _setup_env(tmp_path)
    df = pd.DataFrame(
        {
            "Person ID": list(range(1, 61)),
            "Age": [25 + (i % 30) for i in range(60)],
            "Sleep Duration": [6.5 + (i % 3) * 0.5 for i in range(60)],
            "Blood Pressure": [f"{115 + (i % 20)}/{75 + (i % 15)}" for i in range(60)],
            "Gender": ["Male" if i % 2 == 0 else "Female" for i in range(60)],
        }
    )
    reg = ds_svc.register_csv_bytes(df.to_csv(index=False).encode("utf-8"), "sleep_sample.csv", proj["id"])
    ver_id = reg["version"]["id"]
    ov = reg["version"]["profile"]["overview"]

    assert ov["column_count"] == 5
    assert "Person ID" in ov["identifier_columns"]
    assert ov["target_columns"] == ["Gender"]
    assert ov["feature_count"] == len(ov["numeric_feature_columns"]) + len(ov["categorical_feature_columns"])
    assert len(ov["target_columns"]) + len(ov["identifier_columns"]) + ov["feature_count"] == ov["column_count"]
    assert any(c["column"] == "Blood Pressure" for c in ov["composite_columns"])

    suit = tools.assess_experiment_suitability(proj["id"], ver_id, "Gender")
    assert "Person ID" in suit["identifier_columns"]
    assert suit["approved_scarcity_default"] == [0.1, 0.25, 0.5, 0.75]
    assert len(suit["suitability_findings"]) >= 3

    val = tools.validate_experiment_configuration(
        proj["id"],
        {
            "dataset_version_id": ver_id,
            "name": "Default Academic Study",
            "target_column": "Gender",
            "positive_class": "Male",
        },
    )
    assert val["configuration"]["scarcity_levels"] == [0.1, 0.25, 0.5, 0.75]
    assert val["configuration"]["scarcity_schedule_type"] == "academic_default"
    assert "Person ID" in val["configuration"]["excluded_columns"]
