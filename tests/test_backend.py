"""In-memory ASGI integration tests for the Starlette backend and static frontend."""

import asyncio
import json

from backend.server import app


def _asgi_request(method: str, path: str, query_string: str = "", body: bytes = b"") -> tuple[int, dict[str, str], bytes]:
    """Invoke the Starlette ASGI app directly in-memory without binding a TCP port."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": [(b"content-type", b"application/json")] if body else [],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 8000),
    }
    sent = False
    done_event = asyncio.Event()
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done_event.set()

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


def test_frontend_index_served():
    status, headers, body = _asgi_request("GET", "/")
    assert status == 200
    assert "text/html" in headers.get("content-type", "")
    html = body.decode("utf-8")
    assert "ScarcityLab" in html
    assert "Conversational Synthetic Data Research Workbench" in html


def test_frontend_assets_served():
    import re
    status, _, body = _asgi_request("GET", "/")
    assert status == 200
    html = body.decode("utf-8")
    # Verify every CSS/JS asset referenced by index.html is served with 200
    refs = re.findall(r'(?:src|href)="(/assets/[^"]+|styles\.css|app\.js)"', html)
    assert len(refs) >= 1
    for ref in refs:
        path = ref if ref.startswith("/") else f"/{ref}"
        a_status, _, _ = _asgi_request("GET", path)
        assert a_status == 200


def test_health_endpoint():
    status, _, body = _asgi_request("GET", "/api/health")
    assert status == 200
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["results_ready"] is True
    assert data["counts"]["utility"] >= 12


def test_results_endpoints():
    status, _, body = _asgi_request("GET", "/api/results/summary")
    assert status == 200
    assert json.loads(body)["results_ready"] is True

    _, _, u_body = _asgi_request("GET", "/api/results/utility", "classifier=random_forest")
    assert len(json.loads(u_body)["records"]) > 0

    _, _, f_body = _asgi_request("GET", "/api/results/fidelity")
    assert len(json.loads(f_body)["records"]) > 0

    _, _, p_body = _asgi_request("GET", "/api/results/privacy")
    assert len(json.loads(p_body)["records"]) > 0


def test_synthetic_preview_and_figures():
    status, _, body = _asgi_request(
        "GET",
        "/api/synthetic/preview",
        "generator=ctgan&scarcity_level=0.1&synthetic_ratio=1.0&limit=5",
    )
    assert status == 200
    parsed = json.loads(body)
    assert len(parsed["rows"]) == 5
    assert "target" in parsed["columns"]

    f_status, f_headers, f_body = _asgi_request("GET", "/api/figures/utility_vs_scarcity.png")
    assert f_status == 200
    assert f_headers.get("content-type") == "image/png"
    assert len(f_body) > 1000


def test_experiment_runner_validation():
    status, _, _ = _asgi_request(
        "POST",
        "/api/experiments/run",
        body=json.dumps({"generator": "invalid_gen"}).encode("utf-8"),
    )
    assert status == 400

    status2, _, _ = _asgi_request("GET", "/api/experiments/status/nonexistent")
    assert status2 == 404

    status3, _, _ = _asgi_request("GET", "/api/tests/status/nonexistent")
    assert status3 == 404


def test_studio_upload_and_validation():
    up_status, _, up_body = _asgi_request(
        "POST",
        "/api/studio/upload",
        body=json.dumps({"sample_dataset": "breast_cancer"}).encode("utf-8"),
    )
    assert up_status == 200
    up_data = json.loads(up_body)
    assert up_data["n_rows"] == 569
    assert "target" in up_data["binary_candidates"]
    assert "pii_scan" in up_data

    bad_run, _, _ = _asgi_request(
        "POST",
        "/api/studio/run",
        body=json.dumps({"upload_id": "nonexistent"}).encode("utf-8"),
    )
    assert bad_run == 400

    missing_dl, _, _ = _asgi_request("GET", "/api/studio/download/nonexistent/ctgan")
    assert missing_dl == 404

    missing_rep, _, _ = _asgi_request("GET", "/api/studio/report/nonexistent")
    assert missing_rep == 404
