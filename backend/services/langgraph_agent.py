"""Stateful LangGraph Research Orchestrator for ScarcityLab.

Implements:
- Typed ResearchAgentState
- Durable SQLiteCheckpointSaver (thread_id = conversation_id)
- Conditional routing: START -> load_context -> research_agent <-> tools -> observe_results -> approval_gate (interrupt) -> END
- Gemini / OpenAI tool-calling with deterministic fallback when offline/unconfigured
"""

import json
import os
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from backend.persistence.repository import Repository
from backend.services.agent_tools import build_agent_tools
from backend.services.langgraph_checkpointer import SQLiteCheckpointSaver
from backend.services.tools_service import ResearchTools, ToolAccessError


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def is_langgraph_llm_available() -> bool:
    """Return True if LangGraph + a valid LLM API key are available."""
    _load_dotenv_if_present()
    has_key = bool(
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not has_key:
        return False
    try:
        import langgraph.graph  # noqa: F401
        import langchain_core.tools  # noqa: F401

        return True
    except ImportError:
        return False


def _extract_text_content(raw: Any) -> str:
    """Extract plain text from string or LangChain/Gemini list-of-blocks message content."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for block in raw:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block["text"]))
                elif "content" in block:
                    parts.append(str(block["content"]))
        return "\n".join(p for p in parts if p).strip()
    return str(raw or "")


def _build_llm() -> Any:
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ.get("SCARCITYLAB_OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.1,
            timeout=12,
            max_retries=1,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model=os.environ.get("SCARCITYLAB_GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=api_key,
        temperature=0.1,
        timeout=12,
        max_retries=1,
    )


def _compile_research_graph(
    repo: Repository,
    tools_svc: ResearchTools,
    project_id: str,
    conversation_id: str,
    collected_artifacts: list[dict[str, Any]],
    collected_tool_calls: list[dict[str, Any]],
    status_cb: Callable[[str], None] | None = None,
    llm_override: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    from langchain_core.messages import SystemMessage, ToolMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from langgraph.types import interrupt

    class ResearchAgentState(TypedDict):
        messages: Annotated[list[Any], add_messages]
        project_id: str
        conversation_id: str
        dataset_id: str | None
        dataset_version: str | None
        target_column: str | None
        current_experiment_id: str | None
        experiment_config: dict[str, Any] | None
        pending_approval: dict[str, Any] | None
        active_job_id: str | None
        relevant_result_ids: list[str]
        artifacts: list[dict[str, Any]]
        last_tool_result: str | None
        execution_context: dict[str, Any]
        step_count: int

    lc_tools, pending_approval_holder = build_agent_tools(
        repo=repo,
        tools_svc=tools_svc,
        project_id=project_id,
        conversation_id=conversation_id,
        collected_artifacts=collected_artifacts,
        collected_tool_calls=collected_tool_calls,
        status_cb=status_cb,
    )

    llm = llm_override or _build_llm()
    llm_with_tools = llm.bind_tools(lc_tools)

    def load_context(state: ResearchAgentState) -> dict[str, Any]:
        if status_cb:
            status_cb("Loading research context...")
        conv = repo.get_conversation(conversation_id) or {}
        ds_id = conv.get("active_dataset_id") or state.get("dataset_id")
        ver_id = conv.get("active_version_id") or state.get("dataset_version")
        exp_id = conv.get("active_experiment_id") or state.get("current_experiment_id")
        run_id = conv.get("active_run_id") or state.get("active_job_id")

        # Resolve completed run in project if none selected yet
        if not run_id:
            for r in repo.list_runs():
                exp = repo.get_experiment(r["experiment_id"])
                if exp and exp["project_id"] == project_id and r["status"] == "COMPLETED":
                    run_id = r["id"]
                    break

        target_col = state.get("target_column")
        if ver_id and not target_col:
            ver = repo.get_dataset_version(ver_id)
            if ver:
                bins = ver.get("profile", {}).get("overview", {}).get("binary_candidates", [])
                if bins:
                    target_col = bins[0]

        return {
            "project_id": project_id,
            "conversation_id": conversation_id,
            "dataset_id": ds_id,
            "dataset_version": ver_id,
            "target_column": target_col,
            "current_experiment_id": exp_id,
            "active_job_id": run_id,
            "execution_context": {
                "has_dataset": bool(ver_id),
                "has_completed_run": bool(run_id),
            },
        }

    def research_agent(state: ResearchAgentState) -> dict[str, Any]:
        if status_cb:
            status_cb("Reasoning over research evidence...")
        sys_msg = SystemMessage(
            content=(
                "You are ScarcityLab, an autonomous scientific Synthetic Data Research Agent supporting two modes: "
                "(A) Augmentation Lab (improving model performance under limited training-data availability) and "
                "(B) Standalone Studio (generating an independent synthetic dataset of requested row count, evaluated via TSTR if a target exists or fidelity/quality/privacy if targetless). "
                "Philosophy: 'Don't just generate data. Question it.' "
                "Never fabricate experimental metrics or invent results. Always call the provided tools. "
                "Format responses cleanly without raw LaTeX dollar-sign math blocks. "
                "Keep dataset analyses concise and prioritised: (1) Dataset Health summary, "
                "(2) Top 2-3 prioritised findings (identifier leakage, composite columns like Blood Pressure, target balance), "
                "and (3) Recommended next action. "
                "Always check `assess_experiment_suitability` before proposing an experiment, and challenge "
                "balanced or overly easy targets rather than blindly accepting them. "
                "Always use the approved academic scarcity default [0.1, 0.25, 0.5, 0.75] unless the user explicitly asks for custom levels. "
                "Always describe SMOTE accurately as a conventional k-NN oversampling baseline, not a generative AI model. "
                "Distinguish clearly between: (1) Observed experimental results, (2) Possible explanations, "
                "(3) Hypotheses requiring further experiments, and (4) Conclusions not yet supported. "
                "Empirical DCR and exact-match checks are NOT formal differential privacy guarantees. "
                f"Active State: project_id={state.get('project_id')}, "
                f"dataset_version={state.get('dataset_version')}, "
                f"target_column={state.get('target_column')}, "
                f"current_experiment_id={state.get('current_experiment_id')}, "
                f"active_run_id={state.get('active_job_id')}."
            )
        )
        msgs = [sys_msg, *state["messages"]]
        response = llm_with_tools.invoke(msgs)
        return {
            "messages": [response],
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    def route_after_agent(state: ResearchAgentState) -> str:
        if int(state.get("step_count", 0)) >= 8:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    def observe_results(state: ResearchAgentState) -> dict[str, Any]:
        last_tool_msg = next(
            (m for m in reversed(state["messages"]) if isinstance(m, ToolMessage)),
            None,
        )
        last_content = _extract_text_content(last_tool_msg.content) if last_tool_msg else None
        pending = pending_approval_holder.get("approval")
        return {
            "last_tool_result": last_content[:1500] if last_content else None,
            "pending_approval": pending,
            "artifacts": list(collected_artifacts),
        }

    def route_after_observe(state: ResearchAgentState) -> str:
        pending = state.get("pending_approval")
        if pending and pending.get("requires_interrupt"):
            return "approval_gate"
        return "research_agent"

    def approval_gate(state: ResearchAgentState) -> dict[str, Any]:
        pending = state.get("pending_approval") or {}
        exp_id = str(pending.get("experiment_id") or state.get("current_experiment_id") or "")
        if status_cb:
            status_cb("Waiting for user approval...")
        decision = interrupt(
            {
                "type": "approval_required",
                "action_type": "launch_experiment",
                "experiment_id": exp_id,
            }
        )
        approved = isinstance(decision, dict) and decision.get("decision") == "approved"
        approval_id = decision.get("approval_id") if isinstance(decision, dict) else None
        if approved and exp_id and approval_id:
            try:
                run = tools_svc.start_experiment(project_id, exp_id, str(approval_id))
                repo.update_conversation(conversation_id, active_run_id=run["id"])
                collected_artifacts.append(
                    {"type": "execution_monitor", "run_id": run["id"], "title": f"Execution: {run['id']}"}
                )
                return {
                    "pending_approval": None,
                    "active_job_id": run["id"],
                    "messages": [
                        SystemMessage(
                            content=f"Approval granted. Experiment {exp_id} launched as run {run['id']}."
                        )
                    ],
                }
            except ToolAccessError as exc:
                return {
                    "pending_approval": None,
                    "messages": [SystemMessage(content=f"Launch blocked: {exc.message}")],
                }
        return {
            "pending_approval": None,
            "messages": [SystemMessage(content="User rejected experiment execution.")],
        }

    graph = StateGraph(ResearchAgentState)
    graph.add_node("load_context", load_context)
    graph.add_node("research_agent", research_agent)
    graph.add_node("tools", ToolNode(lc_tools))
    graph.add_node("observe_results", observe_results)
    graph.add_node("approval_gate", approval_gate)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "research_agent")
    graph.add_conditional_edges("research_agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "observe_results")
    graph.add_conditional_edges(
        "observe_results",
        route_after_observe,
        {"approval_gate": "approval_gate", "research_agent": "research_agent"},
    )
    graph.add_edge("approval_gate", "research_agent")

    checkpointer = SQLiteCheckpointSaver(db_path=repo.db_path)
    return graph.compile(checkpointer=checkpointer), pending_approval_holder


def run_langgraph_turn(
    repo: Repository,
    tools_svc: ResearchTools,
    conversation: dict[str, Any],
    history_messages: list[dict[str, Any]],
    user_text: str,
    status_cb: Callable[[str], None] | None = None,
    llm_override: Any | None = None,
) -> dict[str, Any] | None:
    """Execute one stateful LangGraph turn with SQLite checkpointing."""
    if llm_override is None and not is_langgraph_llm_available():
        return None

    from langchain_core.messages import AIMessage, HumanMessage

    project_id = conversation["project_id"]
    conv_id = conversation["id"]
    collected_artifacts: list[dict[str, Any]] = []
    collected_tool_calls: list[dict[str, Any]] = []

    app, pending_holder = _compile_research_graph(
        repo=repo,
        tools_svc=tools_svc,
        project_id=project_id,
        conversation_id=conv_id,
        collected_artifacts=collected_artifacts,
        collected_tool_calls=collected_tool_calls,
        status_cb=status_cb,
        llm_override=llm_override,
    )

    config = {"configurable": {"thread_id": conv_id}, "recursion_limit": 24}

    # Only seed prior history if thread has no checkpoint yet
    existing = app.get_state(config)
    input_messages: list[Any] = []
    if not existing or not existing.values.get("messages"):
        for m in history_messages[-8:]:
            if m["role"] == "user":
                input_messages.append(HumanMessage(content=m["content"]))
            elif m["role"] == "assistant":
                input_messages.append(AIMessage(content=m["content"]))
    input_messages.append(HumanMessage(content=user_text))

    initial_state: dict[str, Any] = {
        "messages": input_messages,
        "project_id": project_id,
        "conversation_id": conv_id,
        "dataset_id": conversation.get("active_dataset_id"),
        "dataset_version": conversation.get("active_version_id"),
        "target_column": None,
        "current_experiment_id": conversation.get("active_experiment_id"),
        "experiment_config": None,
        "pending_approval": None,
        "active_job_id": conversation.get("active_run_id"),
        "relevant_result_ids": [],
        "artifacts": [],
        "last_tool_result": None,
        "execution_context": {},
        "step_count": 0,
    }

    out = app.invoke(initial_state, config=config)
    if "__interrupt__" in out:
        pending = pending_holder.get("approval") or out.get("pending_approval") or {}
        exp_id = pending.get("experiment_id") or conversation.get("active_experiment_id")
        return {
            "reply": f"Experiment `{exp_id}` is paused and awaiting your explicit **Approve & Launch** decision.",
            "artifacts": collected_artifacts,
            "tool_calls": collected_tool_calls,
            "interrupted": True,
        }

    final_msg = out["messages"][-1]
    content = _extract_text_content(getattr(final_msg, "content", ""))
    return {
        "reply": content,
        "artifacts": collected_artifacts,
        "tool_calls": collected_tool_calls,
        "interrupted": False,
    }


def resume_langgraph_approval(
    repo: Repository,
    tools_svc: ResearchTools,
    conversation: dict[str, Any],
    decision: str,
    approval_id: str,
    llm_override: Any | None = None,
) -> dict[str, Any] | None:
    """Resume a paused LangGraph thread after user approves or rejects."""
    if llm_override is None and not is_langgraph_llm_available():
        return None

    from langgraph.types import Command

    conv_id = conversation["id"]
    collected_artifacts: list[dict[str, Any]] = []
    collected_tool_calls: list[dict[str, Any]] = []

    app, _ = _compile_research_graph(
        repo=repo,
        tools_svc=tools_svc,
        project_id=conversation["project_id"],
        conversation_id=conv_id,
        collected_artifacts=collected_artifacts,
        collected_tool_calls=collected_tool_calls,
        llm_override=llm_override,
    )
    config = {"configurable": {"thread_id": conv_id}, "recursion_limit": 24}
    state = app.get_state(config)
    if not state or not state.next:
        return None

    out = app.invoke(
        Command(resume={"decision": decision, "approval_id": approval_id}),
        config=config,
    )
    final_msg = out["messages"][-1]
    return {
        "reply": _extract_text_content(getattr(final_msg, "content", "")),
        "artifacts": collected_artifacts,
        "tool_calls": collected_tool_calls,
    }
