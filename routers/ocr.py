import json
import logging
import os
from functools import lru_cache
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from models.OCRModel import Base64PostModel
from models.RestfulModel import RestfulModel
from utils.ImageHelper import base64_to_ndarray, bytes_to_ndarray
from utils.OCRResultAdapter import to_legacy_result

router = APIRouter(prefix="/ocr", tags=["OCR"])
logger = logging.getLogger("paddleocr_fastapi")

# 上传校验契约：文件名后缀 allowlist 仅作初步过滤（大小写不敏感，支持 .jpg/.jpeg/.png），
# 最终以 bytes_to_ndarray 解码结果为准；解码失败返回 400，避免不可信扩展名/MIME 导致 500。
ALLOWED_FILE_EXTENSIONS = (".jpg", ".jpeg", ".png")
ALLOWED_FILE_EXTENSIONS_LABEL = ".jpg/.jpeg 或 .png"
# Requests connect/read-inactivity budgets, not an end-to-end download deadline.
URL_TIMEOUT_SECONDS = (5, 30)
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
HTTP_413_CONTENT_TOO_LARGE = 413

_ERROR_400 = {400: {"description": "无效输入或图片解码失败"}}
_ERROR_413 = {413: {"description": "图片大小超过上限"}}
_ERROR_502 = {502: {"description": "上游图片 URL 拉取失败或返回非 2xx"}}
_ERROR_503 = {503: {"description": "OCR 后端不可用（如 MPS 不可用）"}}
_ERROR_504 = {504: {"description": "上游图片 URL 拉取超时"}}


def _log_event(level: int, event: str, **fields) -> None:
    payload = {"service": "paddleocr-fastapi", "event": event, **fields}
    logger.log(level, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def max_image_bytes() -> int:
    raw = os.environ.get("OCR_MAX_IMAGE_BYTES")
    if not raw:
        return DEFAULT_MAX_IMAGE_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_IMAGE_BYTES
    return value if value > 0 else DEFAULT_MAX_IMAGE_BYTES


@lru_cache
def get_ocr_backend():
    backend = os.environ.get("OCR_BACKEND", "paddle")
    if backend == "rapidocr-mps":
        from backends.RapidOCRBackend import RapidOCRBackend

        return RapidOCRBackend()
    if backend != "paddle":
        raise ValueError(f"Unsupported OCR_BACKEND: {backend!r}")
    from backends.PaddleOCRBackend import PaddleOCRBackend

    return PaddleOCRBackend()


@router.get('/predict-by-path', response_model=RestfulModel, responses=_ERROR_503, summary="识别本地图片")
def predict_by_path(
        image_path: str,
        ocr_det: bool = True,
        ocr_cls: bool = True,
        ocr_backend=Depends(get_ocr_backend)):
    result = ocr_backend.predict(
        image_path,
        detect=ocr_det,
        classify=ocr_cls,
    )
    restfulModel = RestfulModel(
        resultcode=200,
        message="Success",
        data=to_legacy_result(result))
    return restfulModel


@router.post(
    '/predict-by-base64',
    response_model=RestfulModel,
    responses={**_ERROR_400, **_ERROR_413, **_ERROR_503},
    summary="识别 Base64 数据",
    description="Base64 解码后以实际图像解码为准，解码失败返回 400。",
)
def predict_by_base64(
        base64model: Base64PostModel,
        ocr_backend=Depends(get_ocr_backend)):
    limit = max_image_bytes()
    max_b64_chars = ((limit + 2) // 3) * 4 + 1024
    if len(base64model.base64_str) > max_b64_chars:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-base64",
            reason="payload_too_large",
            limit_bytes=limit,
        )
        raise HTTPException(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            detail=f"图片大小超过上限（最大 {limit} 字节）",
        )
    img = base64_to_ndarray(base64model.base64_str)
    if img is None:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-base64",
            reason="decode_failed",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="图片解码失败，请上传有效的 Base64 编码的 .jpg/.jpeg 或 .png 图片"
        )
    result = ocr_backend.predict(
        img,
        detect=base64model.ocr_det,
        classify=base64model.ocr_cls,
    )
    restfulModel = RestfulModel(
        resultcode=200,
        message="Success",
        data=to_legacy_result(result))
    return restfulModel


@router.post(
    '/predict-by-file',
    response_model=RestfulModel,
    responses={**_ERROR_400, **_ERROR_413, **_ERROR_503},
    summary="识别上传文件",
    description="仅接受 .jpg/.jpeg/.png（大小写不敏感）；以实际解码为准，解码失败返回 400。",
)
def predict_by_file(
        file: UploadFile,
        ocr_det: bool = True,
        ocr_cls: bool = True,
        ocr_backend=Depends(get_ocr_backend)):
    filename = file.filename or ""
    # 校验 1：文件名后缀 allowlist（大小写不敏感，含 .jpeg）
    if not filename.lower().endswith(ALLOWED_FILE_EXTENSIONS):
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-file",
            reason="invalid_extension",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"请上传 {ALLOWED_FILE_EXTENSIONS_LABEL} 格式图片"
        )
    # Synchronous path operations run in FastAPI's worker threadpool. Keep
    # decoding/inference there rather than blocking the ASGI event loop.
    limit = max_image_bytes()
    file_bytes = file.file.read(limit + 1)
    if len(file_bytes) > limit:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-file",
            reason="payload_too_large",
            limit_bytes=limit,
        )
        raise HTTPException(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            detail=f"图片大小超过上限（最大 {limit} 字节）",
        )
    # 校验 2：实际内容解码校验，不信任扩展名/MIME；解码失败返回受控 400 而非 500
    img = bytes_to_ndarray(file_bytes)
    if img is None:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-file",
            reason="decode_failed",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="图片解码失败，请上传有效的 .jpg/.jpeg 或 .png 图片"
        )
    result = ocr_backend.predict(img, detect=ocr_det, classify=ocr_cls)
    restfulModel: RestfulModel = RestfulModel(
        resultcode=200,
        message=filename,
        data=to_legacy_result(result)
    )
    return restfulModel


@router.get(
    '/predict-by-url',
    response_model=RestfulModel,
    responses={**_ERROR_400, **_ERROR_413, **_ERROR_502, **_ERROR_503, **_ERROR_504},
    summary="识别图片 URL",
    description="仅接受 http/https 图片 URL 与 JPEG/PNG 内容（以魔数及解码为准），无效 URL 或解码失败返回 400、超限返回 413、上游超时返回 504、拉取失败或非 2xx 返回 502。",
)
def predict_by_url(
        imageUrl: str,
        ocr_det: bool = True,
        ocr_cls: bool = True,
        ocr_backend=Depends(get_ocr_backend)):
    parsed = urlparse(imageUrl)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="invalid_url",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="请输入有效的 http/https 图片 URL",
        )
    try:
        response = requests.get(imageUrl, timeout=URL_TIMEOUT_SECONDS)
    except requests.Timeout as exc:
        _log_event(
            logging.WARNING,
            "ocr_url_fetch_failed",
            endpoint="predict-by-url",
            reason="timeout",
            error_class=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="获取图片 URL 超时"
        )
    except requests.RequestException as exc:
        _log_event(
            logging.WARNING,
            "ocr_url_fetch_failed",
            endpoint="predict-by-url",
            reason="request_error",
            error_class=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="获取图片 URL 失败"
        )
    if not (200 <= response.status_code < 300):
        _log_event(
            logging.WARNING,
            "ocr_url_fetch_failed",
            endpoint="predict-by-url",
            reason="upstream_status",
            upstream_status=response.status_code,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"获取图片 URL 失败，上游返回 HTTP {response.status_code}"
        )
    limit = max_image_bytes()
    headers = getattr(response, "headers", None)
    if headers and hasattr(headers, "get"):
        raw_len = headers.get("content-length") or headers.get("Content-Length")
        if raw_len is not None:
            try:
                declared_len = int(raw_len)
            except (TypeError, ValueError):
                declared_len = None
            if declared_len is not None and declared_len > limit:
                _log_event(
                    logging.WARNING,
                    "ocr_input_rejected",
                    endpoint="predict-by-url",
                    reason="payload_too_large",
                    limit_bytes=limit,
                    declared_bytes=declared_len,
                )
                raise HTTPException(
                    status_code=HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"图片大小超过上限（最大 {limit} 字节）",
                )
    image_bytes = response.content
    if len(image_bytes) > limit:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="payload_too_large",
            limit_bytes=limit,
            received_bytes=len(image_bytes),
        )
        raise HTTPException(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            detail=f"图片大小超过上限（最大 {limit} 字节）",
        )
    # 仅处理 JPEG/PNG：先以魔数快速过滤，最终以解码结果为准
    if not image_bytes.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="invalid_magic",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"请上传 {ALLOWED_FILE_EXTENSIONS_LABEL} 格式图片"
        )
    img = bytes_to_ndarray(image_bytes)
    if img is None:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="decode_failed",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="图片解码失败，请上传有效的 .jpg/.jpeg 或 .png 图片"
        )
    result = ocr_backend.predict(img, detect=ocr_det, classify=ocr_cls)
    restfulModel: RestfulModel = RestfulModel(
        resultcode=200,
        message="Success",
        data=to_legacy_result(result)
    )
    return restfulModel
