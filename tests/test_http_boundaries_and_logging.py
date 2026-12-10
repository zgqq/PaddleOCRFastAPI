import base64
import json
import logging

import requests
from fastapi.testclient import TestClient

from backends.RapidOCRBackend import MPSUnavailableError
from main import create_app
from utils.ImageHelper import base64_to_ndarray, bytes_to_ndarray


class MustNotPredictBackend:
    def predict(self, image, *, detect=True, classify=True):
        raise AssertionError("predict must not be called for rejected input")


class ReadyBackend:
    def ensure_ready(self):
        return {"status": "ready", "backend": "rapidocr-mps", "device": "mps"}


def test_cors_does_not_combine_wildcard_origin_with_credentials():
    client = TestClient(create_app(ReadyBackend()))
    response = client.options(
        "/health",
        headers={
            "Origin": "https://example.test",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "*"
    assert response.headers.get("access-control-allow-credentials") is None


def test_payload_size_bounds_reject_oversized_file_base64_and_url(monkeypatch):
    monkeypatch.setenv("OCR_MAX_IMAGE_BYTES", "64")
    client = TestClient(create_app(MustNotPredictBackend()))

    # 1. File upload > limit -> 413
    resp = client.post(
        "/ocr/predict-by-file",
        files={"file": ("big.png", b"\x89PNG\r\n\x1a\n" + b"x" * 100, "image/png")},
    )
    assert resp.status_code == 413

    # 2. Base64 payload > encoded bound -> 413
    huge_b64 = base64.b64encode(b"x" * 2048).decode("ascii")
    resp = client.post("/ocr/predict-by-base64", json={"base64_str": huge_b64})
    assert resp.status_code == 413

    # 3. URL response with oversized Content-Length header -> 413
    class HeaderOversizedResponse:
        status_code = 200
        content = b""

        def __init__(self):
            self.headers = {"Content-Length": "4096"}

    monkeypatch.setattr("routers.ocr.requests.get", lambda url, **kwargs: HeaderOversizedResponse())
    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://example.test/big.png"})
    assert resp.status_code == 413

    # 4. URL response without Content-Length whose body exceeds limit -> 413
    class BodyOversizedResponse:
        status_code = 200
        content = b"\x89PNG\r\n\x1a\n" + b"x" * 100

    monkeypatch.setattr("routers.ocr.requests.get", lambda url, **kwargs: BodyOversizedResponse())
    resp = client.get("/ocr/predict-by-url", params={"imageUrl": "https://example.test/big2.png"})
    assert resp.status_code == 413


def test_image_helper_narrow_decode_errors_return_none_and_base64_returns_400():
    assert base64_to_ndarray("not!valid!base64") is None
    assert base64_to_ndarray("") is None
    assert bytes_to_ndarray(b"") is None
    assert bytes_to_ndarray(b"corrupt-image-bytes") is None

    client = TestClient(create_app(MustNotPredictBackend()))
    resp = client.post("/ocr/predict-by-base64", json={"base64_str": "not!valid!base64"})
    assert resp.status_code == 400
    assert "解码失败" in resp.json()["detail"]


def test_tier0_structured_json_logs_on_ready_and_failures_without_leaking_secrets(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="paddleocr_fastapi")

    # /ready success emits single-line JSON ready_ok.
    client = TestClient(create_app(ReadyBackend()))
    assert client.get("/ready").status_code == 200

    # /ready failure emits ready_failed with error_class only (no secret text).
    class BrokenReadyBackend:
        def ensure_ready(self):
            raise RuntimeError("SYNTHETIC-SECRET-PATH-DO-NOT-LOG")

    assert TestClient(create_app(BrokenReadyBackend())).get("/ready").status_code == 503

    # MPSUnavailableError emits mps_unavailable warning.
    class NoMpsBackend:
        def ensure_ready(self):
            raise MPSUnavailableError("PyTorch MPS is unavailable")

    assert TestClient(create_app(NoMpsBackend())).get("/ready").status_code == 503

    # Upstream URL failure emits ocr_url_fetch_failed without logging query secret.
    secret_url = "https://example.test/image.png?token=SYNTHETIC-URL-SECRET-123"

    def raise_timeout(url, **kwargs):
        raise requests.Timeout(f"timeout fetching {url}")

    monkeypatch.setattr("routers.ocr.requests.get", raise_timeout)
    resp = client.get("/ocr/predict-by-url", params={"imageUrl": secret_url})
    assert resp.status_code == 504

    # Invalid base64 emits ocr_input_rejected without logging raw base64 secret.
    secret_b64 = "SYNTHETIC_B64_SECRET_456!!!"
    resp = client.post("/ocr/predict-by-base64", json={"base64_str": secret_b64})
    assert resp.status_code == 400

    records = [json.loads(r.getMessage()) for r in caplog.records if r.name == "paddleocr_fastapi"]
    events = [r["event"] for r in records]
    assert "ready_ok" in events
    assert "ready_failed" in events
    assert "mps_unavailable" in events
    assert "ocr_url_fetch_failed" in events
    assert "ocr_input_rejected" in events
    for line in (r.getMessage() for r in caplog.records):
        assert "\n" not in line
        assert "SYNTHETIC-SECRET-PATH-DO-NOT-LOG" not in line
        assert "SYNTHETIC-URL-SECRET-123" not in line
        assert "SYNTHETIC_B64_SECRET_456" not in line
