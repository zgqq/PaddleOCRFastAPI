import json
import logging
import os
import secrets

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backends.RapidOCRBackend import MPSUnavailableError
from routers import ocr

logger = logging.getLogger("paddleocr_fastapi")


def _log_event(level: int, event: str, **fields) -> None:
    payload = {"service": "paddleocr-fastapi", "event": event, **fields}
    logger.log(level, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _cors_settings() -> tuple[list[str], bool]:
    raw_origins = os.environ.get("OCR_CORS_ALLOW_ORIGINS")
    if raw_origins is None:
        allow_origins = ["*"]
    else:
        stripped = raw_origins.strip()
        if stripped.lower() in ("", "none", "off"):
            allow_origins = []
        else:
            allow_origins = [origin.strip() for origin in stripped.split(",") if origin.strip()]
    requested_credentials = _parse_bool_env("OCR_CORS_ALLOW_CREDENTIALS", default=False)
    # Never combine wildcard origin with credentials.
    allow_credentials = requested_credentials and bool(allow_origins) and ("*" not in allow_origins)
    return allow_origins, allow_credentials


def verify_ocr_auth(request: Request) -> None:
    """Optional Bearer / header token auth gated by OCR_API_TOKEN (off when unset)."""
    expected = os.environ.get("OCR_API_TOKEN", "").strip()
    if not expected:
        return

    supplied = ""
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        supplied = auth_header[7:].strip()
    else:
        supplied = (
            request.headers.get("x-api-key")
            or request.headers.get("x-ocr-token")
            or ""
        ).strip()

    if not supplied or not secrets.compare_digest(supplied, expected):
        _log_event(
            logging.WARNING,
            "ocr_auth_rejected",
            path=request.url.path,
            reason="missing_token" if not supplied else "invalid_token",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )


def create_app(ocr_backend=None):
    app = FastAPI(title="Paddle OCR API",
                  description="基于 Paddle OCR 和 FastAPI 的自用接口")

    allow_origins, allow_credentials = _cors_settings()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if ocr_backend is not None:
        app.dependency_overrides[ocr.get_ocr_backend] = lambda: ocr_backend

    @app.exception_handler(MPSUnavailableError)
    async def mps_unavailable(request: Request, exc: MPSUnavailableError):
        _log_event(
            logging.WARNING,
            "mps_unavailable",
            path=request.url.path,
            detail=str(exc),
        )
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health", tags=["Health"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["Health"], responses={503: {"description": "OCR backend initialization failed or MPS unavailable"}})
    def ready(backend=Depends(ocr.get_ocr_backend)):
        try:
            result = backend.ensure_ready()
        except MPSUnavailableError:
            raise
        except Exception as exc:
            _log_event(
                logging.WARNING,
                "ready_failed",
                error_class=type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OCR backend initialization failed",
            ) from exc
        if isinstance(result, dict):
            _log_event(
                logging.INFO,
                "ready_ok",
                backend=result.get("backend"),
                device=result.get("device"),
            )
        return result

    app.include_router(ocr.router, dependencies=[Depends(verify_ocr_auth)])
    return app


app = create_app()
