"""Async Project, Settings, and Workspace Overview API routes with per-user isolation."""

import asyncio
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.auth_service import AuthError, assert_project_owner, resolve_owner_id
from backend.services.errors import api_error


def make_project_routes(repo: Repository) -> list[Route]:
    async def list_projects(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            projects = await asyncio.to_thread(repo.list_projects, owner_id)
            return JSONResponse({"projects": projects})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def create_project(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        name = str(body.get("name", "")).strip()
        if not name:
            return api_error("MISSING_NAME", "Project name is required.")
        proj = await asyncio.to_thread(repo.create_project, name, str(body.get("description", "")), owner_id)
        return JSONResponse({"project": proj}, status_code=201)

    async def get_project(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            proj = await asyncio.to_thread(assert_project_owner, repo, owner_id, request.path_params["project_id"])
            datasets = await asyncio.to_thread(repo.list_datasets, proj["id"], owner_id)
            experiments = await asyncio.to_thread(repo.list_experiments, proj["id"], owner_id)
            return JSONResponse({"project": proj, "datasets": datasets, "experiments": experiments})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def patch_project(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            pid = request.path_params["project_id"]
            await asyncio.to_thread(assert_project_owner, repo, owner_id, pid)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        proj = await asyncio.to_thread(
            repo.update_project, pid, name=body.get("name"), description=body.get("description")
        )
        return JSONResponse({"project": proj})

    async def delete_project(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            pid = request.path_params["project_id"]
            await asyncio.to_thread(assert_project_owner, repo, owner_id, pid)
            await asyncio.to_thread(repo.delete_project, pid)
            return JSONResponse({"deleted": True})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def overview_summary(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        projects = await asyncio.to_thread(repo.list_projects, owner_id)
        datasets = await asyncio.to_thread(repo.list_datasets, None, owner_id)
        experiments = await asyncio.to_thread(repo.list_experiments, None, owner_id)
        runs = await asyncio.to_thread(repo.list_runs, None, owner_id)
        running_count = sum(1 for r in runs if r["status"] in ("QUEUED", "RUNNING"))
        completed_count = sum(1 for r in runs if r["status"] == "COMPLETED")
        return JSONResponse(
            {
                "counts": {
                    "projects": len(projects),
                    "datasets": len(datasets),
                    "completed_runs": completed_count,
                    "running_runs": running_count,
                },
                "projects": projects,
                "recent_experiments": experiments[:8],
                "recent_datasets": datasets[:8],
                "recent_runs": runs[:8],
            }
        )

    async def get_settings(request: Request) -> JSONResponse:
        try:
            await asyncio.to_thread(resolve_owner_id, request, repo)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        settings = await asyncio.to_thread(repo.get_settings)
        return JSONResponse({"settings": settings})

    async def patch_settings(request: Request) -> JSONResponse:
        try:
            await asyncio.to_thread(resolve_owner_id, request, repo)
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        allowed = {"theme", "default_metric", "default_repetitions", "max_upload_mb"}
        updates = {k: v for k, v in body.items() if k in allowed}
        settings = await asyncio.to_thread(repo.update_settings, updates)
        return JSONResponse({"settings": settings})

    return [
        Route("/api/overview", overview_summary, methods=["GET"]),
        Route("/api/projects", list_projects, methods=["GET"]),
        Route("/api/projects", create_project, methods=["POST"]),
        Route("/api/projects/{project_id:str}", get_project, methods=["GET"]),
        Route("/api/projects/{project_id:str}", patch_project, methods=["PATCH"]),
        Route("/api/projects/{project_id:str}", delete_project, methods=["DELETE"]),
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/settings", patch_settings, methods=["PATCH"]),
    ]
