"""User registration, scrypt password authentication, session tokens, and ownership guards."""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import re
import secrets
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request as UrlRequest, urlopen

from starlette.requests import Request

from backend.persistence.repository import Repository


SESSION_COOKIE_NAME = "scarcitylab_session"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=16384,
        r=8,
        p=1,
    )
    return dk.hex()


class AuthService:
    """Manages user registration, login, and session lifecycle."""

    def __init__(self, repo: Repository) -> None:
        self.repo = repo

    def register(self, email: str, name: str, password: str) -> dict[str, Any]:
        clean_email = email.strip().lower()
        clean_name = name.strip()
        if not _EMAIL_RE.match(clean_email):
            raise AuthError("INVALID_EMAIL", "Please provide a valid email address.")
        if len(clean_name) < 2:
            raise AuthError("INVALID_NAME", "Name must be at least 2 characters.")
        if len(password) < 8:
            raise AuthError("WEAK_PASSWORD", "Password must be at least 8 characters.")
        if self.repo.get_user_by_email(clean_email):
            raise AuthError("EMAIL_EXISTS", "An account with this email already exists.", status_code=409)

        salt_hex = os.urandom(16).hex()
        pw_hash = _hash_password(password, salt_hex)
        user = self.repo.create_user(clean_email, clean_name, pw_hash, salt_hex)
        self.repo.ensure_default_project(owner_id=user["id"])

        token = secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(timespec="seconds")
        self.repo.create_user_session(token, user["id"], expires)
        return {"user": user, "token": token}

    def login(self, email: str, password: str) -> dict[str, Any]:
        clean_email = email.strip().lower()
        user_row = self.repo.get_user_by_email(clean_email)
        if not user_row:
            raise AuthError("INVALID_CREDENTIALS", "Invalid email or password.", status_code=401)
        expected = user_row["password_hash"]
        actual = _hash_password(password, user_row["salt"])
        if not hmac.compare_digest(expected, actual):
            raise AuthError("INVALID_CREDENTIALS", "Invalid email or password.", status_code=401)

        token = secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(timespec="seconds")
        self.repo.create_user_session(token, user_row["id"], expires)
        self.repo.ensure_default_project(owner_id=user_row["id"])
        user = {
            "id": user_row["id"],
            "email": user_row["email"],
            "name": user_row["name"],
            "created_at": user_row["created_at"],
        }
        return {"user": user, "token": token}

    def issue_oauth_session(self, email: str, name: str, provider: str) -> dict[str, Any]:
        """Find or create a user from verified OAuth profile and issue a Bearer session token."""
        clean_email = email.strip().lower()
        if not clean_email:
            raise AuthError("OAUTH_NO_EMAIL", f"{provider} did not return a verified email address.")
        existing = self.repo.get_user_by_email(clean_email)
        if existing:
            user = {
                "id": existing["id"],
                "email": existing["email"],
                "name": existing["name"],
                "created_at": existing["created_at"],
            }
        else:
            salt_hex = os.urandom(16).hex()
            pw_hash = _hash_password(secrets.token_urlsafe(32), salt_hex)
            user = self.repo.create_user(
                clean_email,
                name.strip() or clean_email.split("@")[0],
                pw_hash,
                salt_hex,
                oauth_provider=provider,
            )
        self.repo.ensure_default_project(owner_id=user["id"])
        token = secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(timespec="seconds")
        self.repo.create_user_session(token, user["id"], expires)
        return {"user": user, "token": token}

    def oauth_providers(self) -> dict[str, bool]:
        return {
            "google": bool(os.environ.get("GOOGLE_OAUTH_CLIENT_ID") and os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET")),
            "github": bool(os.environ.get("GITHUB_OAUTH_CLIENT_ID") and os.environ.get("GITHUB_OAUTH_CLIENT_SECRET")),
        }

    def build_oauth_authorize_url(self, provider: str, redirect_uri: str) -> str:
        providers = self.oauth_providers()
        if provider not in providers or not providers[provider]:
            raise AuthError("OAUTH_NOT_CONFIGURED", f"OAuth provider '{provider}' is not configured.", status_code=400)
        state = secrets.token_urlsafe(24)
        self.repo.save_oauth_state(state, provider)
        if provider == "google":
            params = urlencode({
                "client_id": os.environ["GOOGLE_OAUTH_CLIENT_ID"],
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": "openid email profile",
                "state": state,
                "access_type": "online",
                "prompt": "select_account",
            })
            return f"https://accounts.google.com/o/oauth2/v2/auth?{params}"
        params = urlencode({
            "client_id": os.environ["GITHUB_OAUTH_CLIENT_ID"],
            "redirect_uri": redirect_uri,
            "scope": "read:user user:email",
            "state": state,
        })
        return f"https://github.com/login/oauth/authorize?{params}"

    def exchange_oauth_code(self, provider: str, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        if not code or not state or not self.repo.consume_oauth_state(state, provider):
            raise AuthError("INVALID_OAUTH_STATE", "Invalid or expired OAuth state.", status_code=400)
        if provider == "google":
            tok_req = UrlRequest(
                "https://oauth2.googleapis.com/token",
                data=urlencode({
                    "client_id": os.environ["GOOGLE_OAUTH_CLIENT_ID"],
                    "client_secret": os.environ["GOOGLE_OAUTH_CLIENT_SECRET"],
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                }).encode("utf-8"),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            with urlopen(tok_req, timeout=15) as resp:
                tok_data = json.loads(resp.read().decode("utf-8"))
            access_token = tok_data.get("access_token")
            if not access_token:
                raise AuthError("OAUTH_TOKEN_FAILED", "Failed to obtain Google access token.", status_code=400)
            info_req = UrlRequest(
                "https://www.googleapis.com/oauth2/v2/userinfo",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            with urlopen(info_req, timeout=15) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            return self.issue_oauth_session(info.get("email", ""), info.get("name", ""), "google")

        if provider == "github":
            tok_req = UrlRequest(
                "https://github.com/login/oauth/access_token",
                data=urlencode({
                    "client_id": os.environ["GITHUB_OAUTH_CLIENT_ID"],
                    "client_secret": os.environ["GITHUB_OAUTH_CLIENT_SECRET"],
                    "code": code,
                    "redirect_uri": redirect_uri,
                }).encode("utf-8"),
                headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
            )
            with urlopen(tok_req, timeout=15) as resp:
                tok_data = json.loads(resp.read().decode("utf-8"))
            access_token = tok_data.get("access_token")
            if not access_token:
                raise AuthError("OAUTH_TOKEN_FAILED", "Failed to obtain GitHub access token.", status_code=400)
            user_req = UrlRequest(
                "https://api.github.com/user",
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/vnd.github+json", "User-Agent": "ScarcityLab"},
            )
            with urlopen(user_req, timeout=15) as resp:
                uinfo = json.loads(resp.read().decode("utf-8"))
            email = uinfo.get("email") or ""
            if not email:
                em_req = UrlRequest(
                    "https://api.github.com/user/emails",
                    headers={"Authorization": f"Bearer {access_token}", "Accept": "application/vnd.github+json", "User-Agent": "ScarcityLab"},
                )
                with urlopen(em_req, timeout=15) as resp:
                    emails = json.loads(resp.read().decode("utf-8"))
                primary = next((e for e in emails if e.get("primary") and e.get("verified")), None) or (emails[0] if emails else {})
                email = primary.get("email", "")
            return self.issue_oauth_session(email, uinfo.get("name") or uinfo.get("login") or "", "github")

        raise AuthError("OAUTH_NOT_CONFIGURED", f"Unknown OAuth provider '{provider}'.", status_code=400)

    def logout(self, token: str | None) -> None:
        if token:
            self.repo.delete_user_session(token)


def extract_session_token(request: Request) -> str | None:
    cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok
    auth_hdr = request.headers.get("authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return None


def get_request_user(request: Request, repo: Repository) -> dict[str, Any] | None:
    token = extract_session_token(request)
    if not token:
        return None
    return repo.get_user_by_session_token(token)


def resolve_owner_id(request: Request, repo: Repository) -> str:
    """Return authenticated user ID, or require auth by default (SCARCITYLAB_REQUIRE_AUTH=1)."""
    user = get_request_user(request, repo)
    if user:
        return str(user["id"])
    if os.environ.get("SCARCITYLAB_REQUIRE_AUTH", "1") == "1":
        raise AuthError("AUTH_REQUIRED", "Sign in required.", status_code=401)
    return "default"


def assert_project_owner(repo: Repository, owner_id: str, project_id: str) -> dict[str, Any]:
    proj = repo.get_project(project_id)
    if not proj or proj.get("owner_id", "default") != owner_id:
        raise AuthError("FORBIDDEN", "Project not found or access denied.", status_code=404)
    return proj


def assert_dataset_owner(repo: Repository, owner_id: str, dataset_id: str) -> dict[str, Any]:
    ds = repo.get_dataset(dataset_id)
    if not ds:
        raise AuthError("DATASET_NOT_FOUND", "Dataset not found.", status_code=404)
    assert_project_owner(repo, owner_id, ds["project_id"])
    return ds


def assert_experiment_owner(repo: Repository, owner_id: str, experiment_id: str) -> dict[str, Any]:
    exp = repo.get_experiment(experiment_id)
    if not exp:
        raise AuthError("EXPERIMENT_NOT_FOUND", "Experiment not found.", status_code=404)
    assert_project_owner(repo, owner_id, exp["project_id"])
    return exp


def assert_run_owner(repo: Repository, owner_id: str, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    run = repo.get_run(run_id)
    if not run:
        raise AuthError("RUN_NOT_FOUND", "Run not found.", status_code=404)
    exp = assert_experiment_owner(repo, owner_id, run["experiment_id"])
    return run, exp


def assert_conversation_owner(repo: Repository, owner_id: str, conversation_id: str) -> dict[str, Any]:
    conv = repo.get_conversation(conversation_id)
    if not conv:
        raise AuthError("CONVERSATION_NOT_FOUND", "Conversation not found.", status_code=404)
    assert_project_owner(repo, owner_id, conv["project_id"])
    return conv
