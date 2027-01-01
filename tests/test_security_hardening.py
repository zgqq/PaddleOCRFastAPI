"""Security hardening regression tests for PaddleOCRFastAPI.

Covers:
- predict-by-url streaming read cap (prevents OOM on unbounded chunked bodies)
- predict-by-url SSRF validation (IP literals, blocked hostnames, DNS results, redirects)
- predict-by-path env lock-down (OCR_DISABLE_PATH_ENDPOINT & OCR_ALLOWED_PATH_ROOTS)
- env-configurable CORS origins with wildcard+credentials guardrail
- optional OCR_API_TOKEN Bearer/header authentication (off by default for RPA compat)
"""
from __future__ import annotations

import base64
import logging
import socket
from pathlib import Path

from fastapi.testclient import TestClient

from main import create_app


class FakeOCRBackend:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def ensure_ready(self):
        return {"status": "ready", "backend": "fake", "device": "cpu"}

    def predict(self, image, *, detect=True, classify=True):
        self.calls.append(image)
        return [
            {
                "rec_polys": [[[1, 2], [3, 2], [3, 4], [1, 4]]],
                "rec_texts": ["ok"],
                "rec_scores": [0.99],
            }
        ]


class MustNotPredictBackend:
    def ensure_ready(self):
        return {"status": "ready", "backend": "fake", "device": "cpu"}

    def predict(self, image, *, detect=True, classify=True):
        raise AssertionError("predict must not be called for rejected request")


def _png_bytes() -> bytes:
    return Path("screenshots/Swagger.png").read_bytes()


def test_url_streaming_caps_unbounded_chunked_response_and_closes_socket(monkeypatch):
    monkeypatch.setenv("OCR_MAX_IMAGE_BYTES", "128")
    seen_kwargs: dict[str, object] = {}
    yielded_chunks = 0
    closed = False

    class StreamingOversizedResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size=65536):
            nonlocal yielded_chunks
            for _ in range(1000):
                yielded_chunks += 1
                yield b"\x89PNG\r\n\x1a\n" + (b"A" * 56)  # 64 bytes/chunk

        def close(self):
            nonlocal closed
            closed = True

    def fake_get(url, **kwargs):
        seen_kwargs.update(kwargs)
        return StreamingOversizedResponse()

    monkeypatch.setattr("routers.ocr.requests.get", fake_get)
    client = TestClient(create_app(MustNotPredictBackend()))

    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://example.test/huge.png"})
    assert resp.status_code == 413
    assert seen_kwargs.get("stream") is True
    assert seen_kwargs.get("allow_redirects") is False
    # 3 chunks = 192 bytes > 128 limit -> must abort immediately, never draining all 1000 chunks.
    assert yielded_chunks == 3
    assert closed is True


def test_url_streaming_reads_valid_chunked_png_and_closes_socket(monkeypatch):
    raw_png = _png_bytes()
    closed = False

    class StreamingPngResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size=65536):
            for idx in range(0, len(raw_png), 4096):
                yield raw_png[idx : idx + 4096]

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr("routers.ocr.requests.get", lambda url, **kwargs: StreamingPngResponse())
    backend = FakeOCRBackend()
    client = TestClient(create_app(backend))

    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://example.test/ok.png"})
    assert resp.status_code == 200
    assert closed is True
    assert len(backend.calls) == 1


def test_url_ssrf_blocks_private_loopback_link_local_metadata_and_cgnat(monkeypatch):
    def must_not_fetch(*args, **kwargs):
        raise AssertionError("requests.get must not be called for SSRF-blocked target")

    monkeypatch.setattr("routers.ocr.requests.get", must_not_fetch)
    client = TestClient(create_app(MustNotPredictBackend()))

    blocked_urls = [
        "http://127.0.0.1/a.png",
        "http://127.0.0.1:18330/a.png",
        "http://[::1]/a.png",
        "http://[::ffff:127.0.0.1]/a.png",
        "http://0.0.0.0/a.png",
        "http://10.0.0.1/a.png",
        "http://172.16.0.5/a.png",
        "http://192.168.11.1/a.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://localhost/a.png",
        "http://sub.localhost/a.png",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://gateway.prod.ai-infra.home.arpa/a.png",
    ]
    for url in blocked_urls:
        resp = client.get("/ocr/predict-by-url", params={"imageUrl": url})
        assert resp.status_code == 400, f"expected 400 for {url!r}, got {resp.status_code}"


def test_url_ssrf_blocks_dns_resolving_to_private_ip_and_blocks_ssrf_redirect(monkeypatch):
    def must_not_fetch(*args, **kwargs):
        raise AssertionError("requests.get must not be called when DNS resolves to private IP")

    monkeypatch.setattr("routers.ocr.requests.get", must_not_fetch)
    monkeypatch.setattr(
        "routers.ocr.socket.getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.11.80", port))],
    )
    client = TestClient(create_app(MustNotPredictBackend()))
    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://rebind.example.com/a.png"})
    assert resp.status_code == 400

    # Redirect from public host to metadata IP must also be rejected before following.
    monkeypatch.setattr(
        "routers.ocr.socket.getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    fetched: list[str] = []

    class RedirectResponse:
        status_code = 302
        headers = {"Location": "http://169.254.169.254/latest/meta-data/"}

        def close(self):
            return None

    def fake_redirect_get(url, **kwargs):
        fetched.append(url)
        return RedirectResponse()

    monkeypatch.setattr("routers.ocr.requests.get", fake_redirect_get)
    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://public.example.com/start.png"})
    assert resp.status_code == 400
    assert fetched == ["https://public.example.com/start.png"]


def test_predict_by_path_disable_and_allowed_roots_guard(monkeypatch, tmp_path):
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()
    allowed_img = allowed_dir / "ok.png"
    outside_img = outside_dir / "secret.png"
    allowed_img.write_bytes(_png_bytes())
    outside_img.write_bytes(_png_bytes())
    escape_link = allowed_dir / "escape.png"
    escape_link.symlink_to(outside_img)

    # 1. OCR_DISABLE_PATH_ENDPOINT=1 disables endpoint completely.
    monkeypatch.setenv("OCR_DISABLE_PATH_ENDPOINT", "1")
    client = TestClient(create_app(MustNotPredictBackend()))
    resp = client.get("/ocr/predict-by-path", params={"image_path": str(allowed_img)})
    assert resp.status_code == 403

    # 2. OCR_ALLOWED_PATH_ROOTS permits files inside root and rejects outside/traversal/symlink escapes.
    monkeypatch.delenv("OCR_DISABLE_PATH_ENDPOINT")
    monkeypatch.setenv("OCR_ALLOWED_PATH_ROOTS", str(allowed_dir))
    backend = FakeOCRBackend()
    client = TestClient(create_app(backend))

    ok_resp = client.get("/ocr/predict-by-path", params={"image_path": str(allowed_img)})
    assert ok_resp.status_code == 200
    assert len(backend.calls) == 1

    for bad_path in (
        str(outside_img),
        str(allowed_dir / ".." / "outside" / "secret.png"),
        str(escape_link),
    ):
        denied = client.get("/ocr/predict-by-path", params={"image_path": bad_path})
        assert denied.status_code == 403, f"expected 403 for {bad_path!r}, got {denied.status_code}"


def test_cors_env_configuration_and_no_wildcard_with_credentials(monkeypatch):
    # Explicit allowlist reflects allowed origin and rejects unlisted origin.
    monkeypatch.setenv("OCR_CORS_ALLOW_ORIGINS", "https://trusted.example.test, https://other.example.test")
    monkeypatch.setenv("OCR_CORS_ALLOW_CREDENTIALS", "1")
    client = TestClient(create_app(FakeOCRBackend()))

    allowed = client.options(
        "/health",
        headers={
            "Origin": "https://trusted.example.test",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "https://trusted.example.test"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    denied = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.test",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert denied.headers.get("access-control-allow-origin") is None

    # Wildcard origin + OCR_CORS_ALLOW_CREDENTIALS=1 must still suppress allow-credentials.
    monkeypatch.setenv("OCR_CORS_ALLOW_ORIGINS", "*")
    monkeypatch.setenv("OCR_CORS_ALLOW_CREDENTIALS", "1")
    wildcard_client = TestClient(create_app(FakeOCRBackend()))
    wildcard_resp = wildcard_client.options(
        "/health",
        headers={
            "Origin": "https://any.example.test",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert wildcard_resp.headers.get("access-control-allow-origin") == "*"
    assert wildcard_resp.headers.get("access-control-allow-credentials") is None

    # OCR_CORS_ALLOW_ORIGINS=none disables cross-origin reflection.
    monkeypatch.setenv("OCR_CORS_ALLOW_ORIGINS", "none")
    none_client = TestClient(create_app(FakeOCRBackend()))
    none_resp = none_client.options(
        "/health",
        headers={
            "Origin": "https://trusted.example.test",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert none_resp.headers.get("access-control-allow-origin") is None


def test_optional_api_token_auth_gated_by_env_and_never_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="paddleocr_fastapi")
    encoded = base64.b64encode(_png_bytes()).decode("ascii")
    payload = {"base64_str": encoded, "ocr_det": True, "ocr_cls": True}

    # Unset OCR_API_TOKEN -> default unauthenticated predict-by-base64 continues working.
    monkeypatch.delenv("OCR_API_TOKEN", raising=False)
    client = TestClient(create_app(FakeOCRBackend()))
    assert client.post("/ocr/predict-by-base64", json=payload).status_code == 200

    # Set OCR_API_TOKEN -> /ocr/* requires Bearer or X-API-Key, while /health and /ready stay open.
    secret_token = "SYNTHETIC-OCR-API-TOKEN-998877"
    monkeypatch.setenv("OCR_API_TOKEN", secret_token)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    missing = client.post("/ocr/predict-by-base64", json=payload)
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    wrong = client.post(
        "/ocr/predict-by-base64",
        json=payload,
        headers={"Authorization": "Bearer WRONG-SYNTHETIC-TOKEN"},
    )
    assert wrong.status_code == 401

    bearer_ok = client.post(
        "/ocr/predict-by-base64",
        json=payload,
        headers={"Authorization": f"Bearer {secret_token}"},
    )
    assert bearer_ok.status_code == 200

    header_ok = client.post(
        "/ocr/predict-by-base64",
        json=payload,
        headers={"X-API-Key": secret_token},
    )
    assert header_ok.status_code == 200

    for record in caplog.records:
        assert secret_token not in record.getMessage()
        assert "WRONG-SYNTHETIC-TOKEN" not in record.getMessage()
