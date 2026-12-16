"""Conversational Research Workbench routes, SSE streaming, and approval gates."""

import asyncio
import json
from typing import AsyncIterator

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.auth_service import (
    AuthError,
    assert_conversation_owner,
    assert_project_owner,
    assert_run_owner,
    resolve_owner_id,
)
from backend.services.errors import api_error
from backend.services.experiment_service import ExperimentService, ExperimentValidationError
from backend.services.langgraph_agent import resume_langgraph_approval
from backend.services.orchestrator_service import ResearchOrchestrator
from backend.services.tools_service import ResearchTools, ToolAccessError


def make_conversation_routes(
    repo: Repository,
    orchestrator: ResearchOrchestrator,
    tools: ResearchTools,
    exp_svc: ExperimentService,
) -> list[Route]:
    async def list_conversations(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            pid = request.query_params.get("project_id")
            if pid:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, pid)
            convs = await asyncio.to_thread(repo.list_conversations, pid, owner_id)
            return JSONResponse({"conversations": convs})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def create_conversation(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            try:
                body = await request.json()
            except Exception:
                body = {}
            req_pid = body.get("project_id")
            if req_pid:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, str(req_pid))
                pid = str(req_pid)
            else:
                def_proj = await asyncio.to_thread(repo.ensure_default_project, owner_id)
                pid = def_proj["id"]
            title = str(body.get("title") or "New Research Session")
            conv = await asyncio.to_thread(repo.create_conversation, pid, title)
            return JSONResponse({"conversation": conv}, status_code=201)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def get_conversation(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            cid = request.path_params["conversation_id"]
            conv = await asyncio.to_thread(assert_conversation_owner, repo, owner_id, cid)
            messages = await asyncio.to_thread(repo.list_messages, cid)
            return JSONResponse({"conversation": conv, "messages": messages})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def patch_conversation(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            cid = request.path_params["conversation_id"]
            await asyncio.to_thread(assert_conversation_owner, repo, owner_id, cid)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        conv = await asyncio.to_thread(
            repo.update_conversation,
            cid,
            title=body.get("title"),
            active_dataset_id=body.get("active_dataset_id"),
            active_version_id=body.get("active_version_id"),
            active_experiment_id=body.get("active_experiment_id"),
            active_run_id=body.get("active_run_id"),
        )
        return JSONResponse({"conversation": conv})

    async def delete_conversation(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            cid = request.path_params["conversation_id"]
            await asyncio.to_thread(assert_conversation_owner, repo, owner_id, cid)
            await asyncio.to_thread(repo.delete_conversation, cid)
            return JSONResponse({"deleted": True})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def post_message(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            cid = request.path_params["conversation_id"]
            await asyncio.to_thread(assert_conversation_owner, repo, owner_id, cid)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        content = str(body.get("content", "")).strip()
        if not content:
            return api_error("EMPTY_MESSAGE", "Message content cannot be empty.")
        try:
            res = await asyncio.to_thread(
                orchestrator.handle_user_message,
                cid,
                content,
                body.get("attached_version_id"),
            )
            return JSONResponse(res, status_code=201)
        except ToolAccessError as exc:
            return api_error(exc.code, exc.message, status_code=403)
        except ValueError as exc:
            return api_error("NOT_FOUND", str(exc), status_code=404)

    async def stream_message(request: Request) -> JSONResponse | StreamingResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            cid = request.path_params["conversation_id"]
            await asyncio.to_thread(assert_conversation_owner, repo, owner_id, cid)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        content = str(body.get("content", "")).strip()
        if not content:
            return api_error("EMPTY_MESSAGE", "Message content cannot be empty.")

        async def event_stream() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            def status_cb(msg: str) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, ("status", {"status": msg}))

            def _worker() -> None:
                try:
                    res = orchestrator.handle_user_message(
                        cid,
                        content,
                        attached_version_id=body.get("attached_version_id"),
                        status_cb=status_cb,
                    )
                    loop.call_soon_threadsafe(queue.put_nowait, ("result", res))
                except ToolAccessError as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", {"code": exc.code, "message": exc.message}))
                except ValueError as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", {"code": "NOT_FOUND", "message": str(exc)}))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", {"code": "INTERNAL_ERROR", "message": str(exc)}))

            asyncio.create_task(asyncio.to_thread(_worker))

            res: dict[str, Any] | None = None
            while True:
                kind, payload = await queue.get()
                if kind == "status":
                    yield f"event: status\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                elif kind == "error":
                    yield f"event: error\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                    return
                elif kind == "result":
                    res = payload
                    break

            full_text = res["assistant_message"]["content"]
            words = full_text.split(" ")
            chunk_size = 6
            for i in range(0, len(words), chunk_size):
                piece = (" " if i > 0 else "") + " ".join(words[i : i + chunk_size])
                yield f"event: delta\ndata: {json.dumps({'text': piece})}\n\n".encode("utf-8")
                await asyncio.sleep(0.012)
            yield f"event: done\ndata: {json.dumps(res)}\n\n".encode("utf-8")

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async def approve_action(request: Request) -> JSONResponse:
        aid = request.path_params["approval_id"]
        appr = repo.get_approval_event(aid)
        if not appr:
            return api_error("APPROVAL_NOT_FOUND", "Approval event not found.", status_code=404)
        if appr["status"] != "PENDING":
            return api_error("APPROVAL_ALREADY_RESOLVED", f"Approval is already {appr['status']}.")

        # Optional inline edits from the interactive experiment configuration card
        try:
            body = await request.json()
        except Exception:
            body = {}

        conv = repo.get_conversation(appr["conversation_id"]) if appr.get("conversation_id") else None
        project_id = conv["project_id"] if conv else repo.ensure_default_project()["id"]
        exp_id = appr["experiment_id"]

        # If user modified configuration in the card, create a new validated revision
        if body.get("updated_config"):
            orig_exp = repo.get_experiment(exp_id)
            if orig_exp:
                try:
                    new_payload = {
                        "project_id": project_id,
                        "dataset_version_id": orig_exp["dataset_version_id"],
                        "name": orig_exp["name"],
                        "description": orig_exp["description"],
                        "target_column": orig_exp["target_column"],
                        "positive_class": orig_exp["positive_class"],
                        **body["updated_config"],
                    }
                    created = exp_svc.create_validated_experiment(new_payload)
                    exp_id = created["experiment"]["id"]
                    repo.create_approval_event(
                        appr["conversation_id"], "launch_experiment", {"revised_from": appr["id"]}, experiment_id=exp_id
                    )
                except ExperimentValidationError as exc:
                    return api_error(exc.code, exc.message, status_code=400, details=exc.details)

        repo.resolve_approval_event(aid, "APPROVED")
        # If revised, approve the new id too
        if exp_id != appr["experiment_id"]:
            # Find latest pending approval for new exp_id
            # Create and immediately approve for clean audit trail
            rev_appr = repo.create_approval_event(appr["conversation_id"], "launch_experiment", {"revised": True}, experiment_id=exp_id)
            repo.resolve_approval_event(rev_appr["id"], "APPROVED")
            launch_appr_id = rev_appr["id"]
        else:
            launch_appr_id = aid

        try:
            resumed = resume_langgraph_approval(repo, tools, conv, "approved", launch_appr_id) if conv else None
        except Exception:
            resumed = None

        if resumed and resumed.get("reply"):
            run = repo.get_run(conv.get("active_run_id") or "") if conv else None
            if not run:
                runs = repo.list_runs(exp_id)
                run = runs[0] if runs else None
            if not run:
                try:
                    run = tools.start_experiment(project_id, exp_id, launch_appr_id)
                except ToolAccessError as exc:
                    return api_error(exc.code, exc.message, status_code=403)
            if conv:
                repo.update_conversation(conv["id"], active_experiment_id=exp_id, active_run_id=run["id"])
                repo.add_message(
                    conv["id"],
                    "assistant",
                    resumed["reply"],
                    artifacts=resumed.get("artifacts") or [{"type": "execution_monitor", "run_id": run["id"], "experiment_id": exp_id, "title": f"Execution: {run['id']}"}],
                    tool_calls=resumed.get("tool_calls") or [{"tool": "start_experiment", "experiment_id": exp_id, "run_id": run["id"]}],
                )
            return JSONResponse({"approval": repo.get_approval_event(aid), "run": run}, status_code=202)

        try:
            run = tools.start_experiment(project_id, exp_id, launch_appr_id)
        except ToolAccessError as exc:
            return api_error(exc.code, exc.message, status_code=403)

        if conv:
            repo.update_conversation(conv["id"], active_experiment_id=exp_id, active_run_id=run["id"])
            repo.add_message(
                conv["id"],
                "assistant",
                f"Experiment approved and launched (`run_id`: `{run['id']}`). Executing real pipeline jobs in the background.",
                artifacts=[{"type": "execution_monitor", "run_id": run["id"], "experiment_id": exp_id, "title": f"Execution: {run['id']}"}],
                tool_calls=[{"tool": "start_experiment", "experiment_id": exp_id, "run_id": run["id"]}],
            )
        return JSONResponse({"approval": repo.get_approval_event(aid), "run": run}, status_code=202)

    async def reject_action(request: Request) -> JSONResponse:
        aid = request.path_params["approval_id"]
        appr = repo.get_approval_event(aid)
        if not appr:
            return api_error("APPROVAL_NOT_FOUND", "Approval event not found.", status_code=404)
        repo.resolve_approval_event(aid, "REJECTED")
        if appr.get("conversation_id"):
            conv = repo.get_conversation(appr["conversation_id"])
            resumed = None
            if conv:
                try:
                    resumed = resume_langgraph_approval(repo, tools, conv, "rejected", aid)
                except Exception:
                    resumed = None
            repo.add_message(
                appr["conversation_id"],
                "assistant",
                (resumed or {}).get("reply") or "Experiment launch was cancelled before execution. Tell me if you'd like to adjust the parameters.",
            )
        return JSONResponse({"approval": repo.get_approval_event(aid)})

    async def stream_run_events(request: Request) -> JSONResponse | StreamingResponse:
        run_id = request.path_params["run_id"]
        run = repo.get_run(run_id)
        if not run:
            return api_error("RUN_NOT_FOUND", "Run not found.", status_code=404)

        async def sse() -> AsyncIterator[bytes]:
            last_event_id = 0
            for _ in range(180):
                cur_run = repo.get_run(run_id)
                events = repo.list_run_events(run_id, after_id=last_event_id)
                for ev in events:
                    last_event_id = ev["id"]
                    yield f"event: log\ndata: {json.dumps(ev)}\n\n".encode("utf-8")
                jobs = repo.list_run_jobs(run_id)
                counts = {
                    "total": len(jobs),
                    "completed": sum(1 for j in jobs if j["status"] == "COMPLETED"),
                    "failed": sum(1 for j in jobs if j["status"] == "FAILED"),
                }
                yield f"event: status\ndata: {json.dumps({'run': cur_run, 'counts': counts})}\n\n".encode("utf-8")
                if cur_run and cur_run["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    yield f"event: done\ndata: {json.dumps({'status': cur_run['status']})}\n\n".encode("utf-8")
                    break
                await asyncio.sleep(0.8)

        return StreamingResponse(sse(), media_type="text/event-stream")

    return [
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", create_conversation, methods=["POST"]),
        Route("/api/conversations/{conversation_id:str}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{conversation_id:str}", patch_conversation, methods=["PATCH"]),
        Route("/api/conversations/{conversation_id:str}", delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{conversation_id:str}/messages", post_message, methods=["POST"]),
        Route("/api/conversations/{conversation_id:str}/messages/stream", stream_message, methods=["POST"]),
        Route("/api/approvals/{approval_id:str}/approve", approve_action, methods=["POST"]),
        Route("/api/approvals/{approval_id:str}/reject", reject_action, methods=["POST"]),
        Route("/api/runs/{run_id:str}/events/stream", stream_run_events, methods=["GET"]),
    ]
