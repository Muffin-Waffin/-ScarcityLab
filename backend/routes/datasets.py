"""Dataset library, versioning, schema, profiling, and PII routes."""

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.dataset_service import DatasetService, DatasetValidationError
from backend.services.errors import api_error


def make_dataset_routes(repo: Repository, ds_svc: DatasetService) -> list[Route]:
    async def list_datasets(request: Request) -> JSONResponse:
        pid = request.query_params.get("project_id")
        return JSONResponse({"datasets": repo.list_datasets(pid)})

    async def upload_dataset(request: Request) -> JSONResponse:
        try:
            form = await request.form()
        except Exception:
            return api_error("INVALID_FORM", "Expected multipart/form-data upload.")
        file_obj = form.get("file")
        if file_obj is None:
            return api_error("MISSING_FILE", "No 'file' field was provided.")
        project_id = str(form.get("project_id") or repo.ensure_default_project()["id"])
        raw_bytes = await file_obj.read()
        filename = getattr(file_obj, "filename", "dataset.csv") or "dataset.csv"
        try:
            res = ds_svc.register_csv_bytes(raw_bytes, filename, project_id=project_id, source_type="upload")
            return JSONResponse(res, status_code=201)
        except DatasetValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def register_sample_dataset(request: Request) -> JSONResponse:
        sample_name = request.path_params["sample_name"]
        project_id = request.query_params.get("project_id") or repo.ensure_default_project()["id"]
        try:
            res = ds_svc.register_sample(sample_name, project_id=project_id)
            return JSONResponse(res, status_code=201)
        except DatasetValidationError as exc:
            return api_error(exc.code, exc.message, status_code=400, details=exc.details)

    async def get_dataset(request: Request) -> JSONResponse:
        ds = repo.get_dataset(request.path_params["dataset_id"])
        if not ds:
            return api_error("DATASET_NOT_FOUND", "Dataset not found.", status_code=404)
        versions = repo.list_dataset_versions(ds["id"])
        return JSONResponse({"dataset": ds, "versions": versions})

    async def list_versions(request: Request) -> JSONResponse:
        ds_id = request.path_params["dataset_id"]
        if not repo.get_dataset(ds_id):
            return api_error("DATASET_NOT_FOUND", "Dataset not found.", status_code=404)
        return JSONResponse({"versions": repo.list_dataset_versions(ds_id)})

    async def get_version(request: Request) -> JSONResponse:
        ver = repo.get_dataset_version(request.path_params["version_id"])
        if not ver:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse({"version": ver})

    async def get_version_preview(request: Request) -> JSONResponse:
        page = max(1, int(request.query_params.get("page", "1")))
        page_size = min(100, max(5, int(request.query_params.get("page_size", "20"))))
        prev = ds_svc.preview_version(request.path_params["version_id"], page=page, page_size=page_size)
        if not prev:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse(prev)

    async def patch_version_schema(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        ver = repo.update_version_schema_or_pii(
            request.path_params["version_id"],
            confirmed_schema=body.get("confirmed_schema"),
        )
        if not ver:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse({"version": ver})

    async def post_pii_actions(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        actions = body.get("pii_actions", {})
        if not isinstance(actions, dict):
            return api_error("INVALID_PII_ACTIONS", "pii_actions must be a column-to-action map.")
        ver = repo.update_version_schema_or_pii(
            request.path_params["version_id"],
            pii_actions=actions,
        )
        if not ver:
            return api_error("VERSION_NOT_FOUND", "Dataset version not found.", status_code=404)
        return JSONResponse({"version": ver})

    async def delete_dataset(request: Request) -> JSONResponse:
        ok = ds_svc.delete_dataset_and_files(request.path_params["dataset_id"])
        if not ok:
            return api_error("DATASET_NOT_FOUND", "Dataset not found.", status_code=404)
        return JSONResponse({"deleted": True})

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
