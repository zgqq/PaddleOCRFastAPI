import json
import logging

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backends.RapidOCRBackend import MPSUnavailableError
from routers import ocr

logger = logging.getLogger("paddleocr_fastapi")


def _log_event(level: int, event: str, **fields) -> None:
    payload = {"service": "paddleocr-fastapi", "event": event, **fields}
    logger.log(level, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def create_app(ocr_backend=None):
    app = FastAPI(title="Paddle OCR API",
                  description="基于 Paddle OCR 和 FastAPI 的自用接口")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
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

    app.include_router(ocr.router)
    return app


app = create_app()
