"""Offline OpenAPI contract regression tests for PaddleOCRFastAPI."""
from fastapi.testclient import TestClient

from main import create_app


class MustNotPredictBackend:
    def ensure_ready(self):
        return {"status": "ready", "backend": "fake", "device": "cpu"}

    def predict(self, image, *, detect=True, classify=True):
        raise AssertionError("predict must not be called for rejected input")


def test_openapi_documents_actual_error_status_codes():
    client = TestClient(create_app(MustNotPredictBackend()))
    openapi = client.get("/openapi.json").json()
    paths = openapi["paths"]

    assert {"200", "503"}.issubset(paths["/ready"]["get"]["responses"])
    assert {"200", "422", "503"}.issubset(paths["/ocr/predict-by-path"]["get"]["responses"])
    assert {"200", "400", "413", "422", "503"}.issubset(paths["/ocr/predict-by-base64"]["post"]["responses"])
    assert {"200", "400", "413", "422", "503"}.issubset(paths["/ocr/predict-by-file"]["post"]["responses"])
    assert {"200", "400", "413", "422", "502", "503", "504"}.issubset(
        paths["/ocr/predict-by-url"]["get"]["responses"]
    )


def test_predict_by_url_rejects_non_http_scheme_with_400_without_outbound_fetch(monkeypatch):
    def must_not_fetch(*args, **kwargs):
        raise AssertionError("requests.get must not be called for non-http(s) URL")

    monkeypatch.setattr("routers.ocr.requests.get", must_not_fetch)
    client = TestClient(create_app(MustNotPredictBackend()))

    for bad_url in ("1", "", "ftp://example.test/a.png", "file:///etc/passwd", "http://"):
        resp = client.get("/ocr/predict-by-url", params={"imageUrl": bad_url})
        assert resp.status_code == 400, f"expected 400 for {bad_url!r}, got {resp.status_code}"
        assert "http/https" in resp.json()["detail"]
