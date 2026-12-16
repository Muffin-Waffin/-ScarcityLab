"""Structured API error responses."""

from typing import Any
from starlette.responses import JSONResponse


def api_error(
    code: str,
    message: str,
    status_code: int = 400,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    """Return a consistent structured error payload without leaking internals."""
    return JSONResponse(
        {
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            }
        },
        status_code=status_code,
    )
