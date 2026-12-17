"""Async authentication routes: register, login, Bearer token, OAuth 2.0 (Google/GitHub), and logout."""

import asyncio
import os

from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route

from backend.persistence.repository import Repository
from backend.services.auth_service import (
    AuthError,
    AuthService,
    SESSION_COOKIE_NAME,
    extract_session_token,
    get_request_user,
)
from backend.services.errors import api_error


def _session_cookie_kwargs() -> dict[str, object]:
    samesite = os.environ.get("SCARCITYLAB_COOKIE_SAMESITE", "lax").strip().lower()
    if samesite not in {"lax", "strict", "none"}:
        samesite = "lax"
    secure = samesite == "none" or os.environ.get("SCARCITYLAB_COOKIE_SECURE", "0") == "1"
    return {
        "httponly": True,
        "samesite": samesite,
        "secure": secure,
        "max_age": 7 * 24 * 3600,
        "path": "/",
    }


def make_auth_routes(repo: Repository, auth_svc: AuthService) -> list[Route]:
    async def register(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            res = await asyncio.to_thread(
                auth_svc.register,
                str(body.get("email", "")),
                str(body.get("name", "")),
                str(body.get("password", "")),
            )
            resp = JSONResponse({"user": res["user"], "token": res["token"], "token_type": "bearer"}, status_code=201)
            resp.set_cookie(SESSION_COOKIE_NAME, res["token"], **_session_cookie_kwargs())
            return resp
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def login(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return api_error("INVALID_JSON", "Invalid JSON body.")
        try:
            res = await asyncio.to_thread(
                auth_svc.login,
                str(body.get("email", "")),
                str(body.get("password", "")),
            )
            resp = JSONResponse({"user": res["user"], "token": res["token"], "token_type": "bearer"})
            resp.set_cookie(SESSION_COOKIE_NAME, res["token"], **_session_cookie_kwargs())
            return resp
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def issue_token(request: Request) -> JSONResponse:
        """OAuth2-compatible Bearer token endpoint accepting JSON or form-encoded username/password."""
        ctype = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in ctype or "multipart/form-data" in ctype:
            form = await request.form()
            email = str(form.get("username") or form.get("email") or "")
            password = str(form.get("password") or "")
        else:
            try:
                body = await request.json()
            except Exception:
                return api_error("INVALID_JSON", "Invalid JSON body.")
            email = str(body.get("email") or body.get("username") or "")
            password = str(body.get("password") or "")
        try:
            res = await asyncio.to_thread(auth_svc.login, email, password)
            return JSONResponse({"access_token": res["token"], "token_type": "bearer", "user": res["user"]})
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def logout(request: Request) -> JSONResponse:
        token = extract_session_token(request)
        await asyncio.to_thread(auth_svc.logout, token)
        resp = JSONResponse({"logged_out": True})
        resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return resp

    async def me(request: Request) -> JSONResponse:
        user = await asyncio.to_thread(get_request_user, request, repo)
        require_auth = os.environ.get("SCARCITYLAB_REQUIRE_AUTH", "1") == "1"
        return JSONResponse({
            "authenticated": user is not None,
            "require_auth": require_auth,
            "user": user,
            "oauth_providers": auth_svc.oauth_providers(),
        })

    async def providers(request: Request) -> JSONResponse:
        return JSONResponse({"providers": auth_svc.oauth_providers()})

    async def oauth_start(request: Request) -> JSONResponse | RedirectResponse:
        provider = request.path_params["provider"]
        base_url = str(request.base_url).rstrip("/")
        redirect_uri = f"{base_url}/api/auth/oauth/{provider}/callback"
        try:
            url = await asyncio.to_thread(auth_svc.build_oauth_authorize_url, provider, redirect_uri)
            return RedirectResponse(url, status_code=302)
        except AuthError as exc:
            return api_error(exc.code, exc.message, status_code=exc.status_code)

    async def oauth_callback(request: Request) -> JSONResponse | RedirectResponse:
        provider = request.path_params["provider"]
        code = request.query_params.get("code", "")
        state = request.query_params.get("state", "")
        base_url = str(request.base_url).rstrip("/")
        redirect_uri = f"{base_url}/api/auth/oauth/{provider}/callback"
        frontend_base = os.environ.get("SCARCITYLAB_FRONTEND_URL", "").strip().rstrip("/")
        try:
            res = await asyncio.to_thread(auth_svc.exchange_oauth_code, provider, code, state, redirect_uri)
            resp = RedirectResponse(f"{frontend_base}/#/workbench?oauth_token={res['token']}", status_code=302)
            resp.set_cookie(SESSION_COOKIE_NAME, res["token"], **_session_cookie_kwargs())
            return resp
        except AuthError as exc:
            return RedirectResponse(f"{frontend_base}/#/workbench?auth_error={exc.message}", status_code=302)

    return [
        Route("/api/auth/register", register, methods=["POST"]),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/auth/token", issue_token, methods=["POST"]),
        Route("/api/auth/logout", logout, methods=["POST"]),
        Route("/api/auth/me", me, methods=["GET"]),
        Route("/api/auth/providers", providers, methods=["GET"]),
        Route("/api/auth/oauth/{provider:str}/start", oauth_start, methods=["GET"]),
        Route("/api/auth/oauth/{provider:str}/callback", oauth_callback, methods=["GET"]),
    ]
