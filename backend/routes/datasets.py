"""Async dataset library, versioning, schema, profiling, and PII routes with user isolation."""

import asyncio
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.auth_service import (
    AuthError,
    assert_dataset_owner,
    assert_project_owner,
    resolve_owner_id,
)
from backend.services.dataset_service import DatasetService, DatasetValidationError
from backend.services.errors import api_error


def make_dataset_routes(repo: Repository, ds_svc: DatasetService) -> list[Route]:
    async def list_datasets(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            pid = request.query_params.get("project_id")
            if pid:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, pid)
            datasets = await asyncio.to_thread(repo.list_datasets, pid, owner_id)
            return JSONResponse({"datasets": datasets})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def upload_dataset(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            form = await request.form()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_FORM", "Expected multipart/form-data upload.")
        file_obj = form.get("file")
        if file_obj is None:
            return api_error("MISSING_FILE", "No 'file' field was provided.")
        req_pid = form.get("project_id")
        if req_pid:
            try:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, str(req_pid))
                project_id = str(req_pid)
            except AuthError as exc:
                return api_error(exc.code, exc.message, status_code=exc.status_code)
        else:
            def_proj = await asyncio.to_thread(repo.ensure_default_project, owner_id)
            project_id = def_proj["id"]

        raw_bytes = await file_obj.read()
        filename = getattr(file_obj, "filename", "dataset.csv") or "dataset.csv"
        try:
            res = await asyncio.to_thread(
                ds_svc.register_csv_bytes, raw_bytes, filename, project_id, "upload"
            )
            return JSONResponse(res, status_code=201)
        except DatasetValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def register_sample_dataset(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            sample_name = request.path_params["sample_name"]
            req_pid = request.query_params.get("project_id")
            if req_pid:
                await asyncio.to_thread(assert_project_owner, repo, owner_id, req_pid)
                project_id = req_pid
            else:
                def_proj = await asyncio.to_thread(repo.ensure_default_project, owner_id)
                project_id = def_proj["id"]
            res = await asyncio.to_thread(ds_svc.register_sample, sample_name, project_id)
            return JSONResponse(res, status_code=201)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except DatasetValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def get_dataset(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            ds = await asyncio.to_thread(assert_dataset_owner, repo, owner_id, request.path_params["dataset_id"])
            versions = await asyncio.to_thread(repo.list_dataset_versions, ds["id"])
            return JSONResponse({"dataset": ds, "versions": versions})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def list_versions(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            ds_id = request.path_params["dataset_id"]
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, ds_id)
            versions = await asyncio.to_thread(repo.list_dataset_versions, ds_id)
            return JSONResponse({"versions": versions})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def get_version(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, request.path_params["dataset_id"])
            ver = await asyncio.to_thread(repo.get_dataset_version, request.path_params["version_id"])
            if not ver:
                return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
            return JSONResponse({"version": ver})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def get_version_preview(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, request.path_params["dataset_id"])
            page = max(1, int(request.query_params.get("page", "1")))
            page_size = min(100, max(5, int(request.query_params.get("page_size", "20"))))
            prev = await asyncio.to_thread(ds_svc.preview_version, request.path_params["version_id"], page, page_size)
            if not prev:
                return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
            return JSONResponse(prev)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def patch_version_schema(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, request.path_params["dataset_id"])
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        ver = await asyncio.to_thread(
            repo.update_version_schema_or_pii,
            request.path_params["version_id"],
            confirmed_schema=body.get("confirmed_schema"),
        )
        if not ver:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse({"version": ver})

    async def post_pii_actions(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, request.path_params["dataset_id"])
            body = await request.json()
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        actions = body.get("pii_actions", {})
        if not isinstance(actions, dict):
            return api_error("INVALID_PII_ACTIONS", "pii_actions must be a column-to-action map.")
        ver = await asyncio.to_thread(
            repo.update_version_schema_or_pii,
            request.path_params["version_id"],
            pii_actions=actions,
        )
        if not ver:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse({"version": ver})

    async def delete_dataset(request: Request) -> JSONResponse:
        try:
            owner_id = await asyncio.to_thread(resolve_owner_id, request, repo)
            ds_id = request.path_params["dataset_id"]
            await asyncio.to_thread(assert_dataset_owner, repo, owner_id, ds_id)
            ok = await asyncio.to_thread(ds_svc.delete_dataset_and_files, ds_id)
            if not ok:
                return api_error("DATASET_NOT_FOUND", "Dataset not found.", status_code=404)
            return JSONResponse({"deleted": True})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    return [
        Route("/api/datasets", list_datasets, methods=["GET"]),
        Route("/api/datasets/upload", upload_dataset, methods=["POST"]),
        Route("/api/datasets/samples/{sample_name:str}", register_sample_dataset, methods=["POST"]),
        Route("/api/datasets/{dataset_id:str}", get_dataset, methods=["GET"]),
        Route("/api/datasets/{dataset_id:str}", delete_dataset, methods=["DELETE"]),
        Route("/api/datasets/{dataset_id:str}/versions", list_versions, methods=["GET"]),
        Route("/api/datasets/{dataset_id:str}/versions/{version_id:str}", get_version, methods=["GET"]),
        Route("/api/datasets/{dataset_id:str}/versions/{version_id:str}/preview", get_version_preview, methods=["GET"]),
        Route("/api/datasets/{dataset_id:str}/versions/{version_id:str}/schema", patch_version_schema, methods=["PATCH"]),
        Route("/api/datasets/{dataset_id:str}/versions/{version_id:str}/pii-actions", post_pii_actions, methods=["POST"]),
    ]
