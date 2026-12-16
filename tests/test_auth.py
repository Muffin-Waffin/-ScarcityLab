"""Tests for user registration, sign-in, session isolation, and SCARCITYLAB_REQUIRE_AUTH."""

import json
import pytest

from backend import server
from backend.persistence.database import init_db
from tests.test_backend import _asgi_request


@pytest.fixture(autouse=True)
def isolated_auth_db(tmp_path, monkeypatch):
    db_file = tmp_path / "auth_test.sqlite3"
    init_db(db_file)
    monkeypatch.setattr(server.REPO, "db_path", db_file)
    monkeypatch.setattr(server.DATASET_SVC, "storage_dir", tmp_path / "dataset_versions")
    (tmp_path / "dataset_versions").mkdir(parents=True, exist_ok=True)
    server.REPO.ensure_default_project()


def test_user_register_login_and_strict_isolation(monkeypatch):
    monkeypatch.setenv("SCARCITYLAB_REQUIRE_AUTH", "1")

    # Unauthenticated request must return 401 when SCARCITYLAB_REQUIRE_AUTH=1
    st_unauth, _, _ = _asgi_request("GET", "/api/projects")
    assert st_unauth == 401

    # Register User A
    st_a, _, body_a = _asgi_request(
        "POST",
        "/api/auth/register",
        body=json.dumps({"email": "alice@example.com", "name": "Alice", "password": "password123"}).encode("utf-8"),
    )
    assert st_a == 201
    tok_a = json.loads(body_a)["token"]

    # Register User B
    st_b, _, body_b = _asgi_request(
        "POST",
        "/api/auth/register",
        body=json.dumps({"email": "bob@example.com", "name": "Bob", "password": "password456"}).encode("utf-8"),
    )
    assert st_b == 201
    tok_b = json.loads(body_b)["token"]

    # Helper with Bearer header
    async def req_with_token(method: str, path: str, token: str, payload: dict | None = None):
        import asyncio
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": b"",
            "headers": [
                (b"authorization", f"Bearer {token}".encode("latin-1")),
                (b"content-type", b"application/json"),
            ],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8000),
        }
        raw = json.dumps(payload).encode("utf-8") if payload else b""
        sent = False
        status = 500
        chunks = []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await server.app(scope, receive, send)
        return status, json.loads(b"".join(chunks).decode("utf-8"))

    import asyncio

    # Alice creates a project
    st_p, data_p = asyncio.run(req_with_token("POST", "/api/projects", tok_a, {"name": "Alice Secret Project"}))
    assert st_p == 201
    alice_proj_id = data_p["project"]["id"]

    # Bob lists projects -> must NOT see Alice's project
    st_list_b, data_list_b = asyncio.run(req_with_token("GET", "/api/projects", tok_b))
    assert st_list_b == 200
    bob_proj_ids = [p["id"] for p in data_list_b["projects"]]
    assert alice_proj_id not in bob_proj_ids

    # Bob tries to access Alice's project directly -> 404/403
    st_forbid, _ = asyncio.run(req_with_token("GET", f"/api/projects/{alice_proj_id}", tok_b))
    assert st_forbid in (403, 404)

    # Alice logs in again with password
    st_login, _, body_login = _asgi_request(
        "POST",
        "/api/auth/login",
        body=json.dumps({"email": "alice@example.com", "password": "password123"}).encode("utf-8"),
    )
    assert st_login == 200
    assert json.loads(body_login)["user"]["email"] == "alice@example.com"
    assert json.loads(body_login)["token_type"] == "bearer"

    # Bearer token endpoint (/api/auth/token)
    st_tok, _, body_tok = _asgi_request(
        "POST",
        "/api/auth/token",
        body=json.dumps({"username": "alice@example.com", "password": "password123"}).encode("utf-8"),
    )
    assert st_tok == 200
    tok_data = json.loads(body_tok)
    assert tok_data["token_type"] == "bearer"
    assert tok_data["access_token"]

    # OAuth providers & session issuance
    st_prov, _, body_prov = _asgi_request("GET", "/api/auth/providers")
    assert st_prov == 200
    assert "google" in json.loads(body_prov)["providers"]

    oauth_res = server.AUTH_SVC.issue_oauth_session("carol@example.com", "Carol OAuth", "google")
    st_c, data_c = asyncio.run(req_with_token("GET", "/api/projects", oauth_res["token"]))
    assert st_c == 200
    assert all(p["owner_id"] == oauth_res["user"]["id"] for p in data_c["projects"])
