"""Project, Settings, and Workspace Overview API routes."""

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.errors import api_error


def make_project_routes(repo: Repository) -> list[Route]:
    async def list_projects(request: Request) -> JSONResponse:
        return JSONResponse({"projects": repo.list_projects()})

    async def create_project(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        name = str(body.get("name", "")).strip()
        if not name:
            return api_error("MISSING_NAME", "Project name is required.")
        proj = repo.create_project(name, str(body.get("description", "")))
        return JSONResponse({"project": proj}, status_code=201)

    async def get_project(request: Request) -> JSONResponse:
        proj = repo.get_project(request.path_params["project_id"])
        if not proj:
            return api_error("PROJECT_NOT_FOUND", "Project not found.", status_code=404)
        datasets = repo.list_datasets(proj["id"])
        experiments = repo.list_experiments(proj["id"])
        return JSONResponse({"project": proj, "datasets": datasets, "experiments": experiments})

    async def patch_project(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        proj = repo.update_project(
            request.path_params["project_id"],
            name=body.get("name"),
            description=body.get("description"),
        )
        if not proj:
            return api_error("PROJECT_NOT_FOUND", "Project not found.", status_code=404)
        return JSONResponse({"project": proj})

    async def delete_project(request: Request) -> JSONResponse:
        ok = repo.delete_project(request.path_params["project_id"])
        if not ok:
            return api_error("PROJECT_NOT_FOUND", "Project not found.", status_code=404)
        return JSONResponse({"deleted": True})

    async def overview_summary(request: Request) -> JSONResponse:
        projects = repo.list_projects()
        datasets = repo.list_datasets()
        experiments = repo.list_experiments()
        runs = repo.list_runs()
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
        return JSONResponse({"settings": repo.get_settings()})

    async def patch_settings(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Request body must be valid JSON.")
        allowed = {"theme", "default_metric", "default_repetitions", "max_upload_mb"}
        updates = {k: v for k, v in body.items() if k in allowed}
        return JSONResponse({"settings": repo.update_settings(updates)})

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
