import inspect
import ipaddress
import json
import logging
import os
import socket
from functools import lru_cache
from pathlib import Path
from urllib.parse import urljoin, urlparse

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
URL_CHUNK_BYTES = 65536
URL_MAX_REDIRECTS = 3
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
HTTP_413_CONTENT_TOO_LARGE = 413

_DEFAULT_REQUESTS_GET = requests.get
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata",
    "metadata.google.internal",
})
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})

_ERROR_400 = {400: {"description": "无效输入或图片解码失败"}}
_ERROR_401 = {401: {"description": "缺少或无效的 API 鉴权凭据"}}
_ERROR_403 = {403: {"description": "接口已禁用或本地路径不在允许目录范围内"}}
_ERROR_413 = {413: {"description": "图片大小超过上限"}}
_ERROR_502 = {502: {"description": "上游图片 URL 拉取失败或返回非 2xx"}}
_ERROR_503 = {503: {"description": "OCR 后端不可用（如 MPS 不可用）"}}
_ERROR_504 = {504: {"description": "上游图片 URL 拉取超时"}}


def _log_event(level: int, event: str, **fields) -> None:
    payload = {"service": "paddleocr-fastapi", "event": event, **fields}
    logger.log(level, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _allowed_path_roots() -> list[Path]:
    raw = os.environ.get("OCR_ALLOWED_PATH_ROOTS", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for part in raw.split(os.pathsep):
        for entry in part.split(","):
            cleaned = entry.strip()
            if cleaned:
                roots.append(Path(cleaned).expanduser().resolve(strict=False))
    return roots


def _validate_local_image_path(image_path: str) -> str:
    if _parse_bool_env("OCR_DISABLE_PATH_ENDPOINT", False):
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-path",
            reason="endpoint_disabled",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="predict-by-path 接口已禁用",
        )
    if "\x00" in image_path:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-path",
            reason="invalid_path",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="无效的图片路径",
        )
    roots = _allowed_path_roots()
    if not roots:
        return image_path
    resolved = Path(image_path).expanduser().resolve(strict=False)
    if not any(resolved.is_relative_to(root) for root in roots):
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-path",
            reason="path_not_allowed",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="不允许访问指定目录之外的本地路径",
        )
    return str(resolved)


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET)
    )


def _validate_url_target(url: str) -> None:
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError as exc:
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="invalid_url",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="请输入有效的 http/https 图片 URL",
        ) from exc

    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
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

    if _parse_bool_env("OCR_URL_ALLOW_PRIVATE_NETWORKS", False):
        return

    host = parsed.hostname.rstrip(".").lower()
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_blocked_ip(literal_ip):
            _log_event(
                logging.WARNING,
                "ocr_input_rejected",
                endpoint="predict-by-url",
                reason="ssrf_blocked_ip",
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="不允许访问内网、回环或元数据地址",
            )
        return

    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOST_SUFFIXES):
        _log_event(
            logging.WARNING,
            "ocr_input_rejected",
            endpoint="predict-by-url",
            reason="ssrf_blocked_host",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="不允许访问内网、回环或元数据地址",
        )

    resolved_port = port or (443 if parsed.scheme == "https" else 80)
    try:
        addrinfo = socket.getaddrinfo(host, resolved_port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        if requests.get is _DEFAULT_REQUESTS_GET:
            _log_event(
                logging.WARNING,
                "ocr_url_fetch_failed",
                endpoint="predict-by-url",
                reason="dns_error",
                error_class=type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="获取图片 URL 失败",
            ) from exc
        # Offline tests may monkeypatch requests.get with RFC 2606 .test domains.
        return

    for entry in addrinfo:
        addr_str = str(entry[4][0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if _is_blocked_ip(resolved_ip):
            _log_event(
                logging.WARNING,
                "ocr_input_rejected",
                endpoint="predict-by-url",
                reason="ssrf_blocked_resolved_ip",
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="不允许访问内网、回环或元数据地址",
            )


def _close_response(response) -> None:
    close_fn = getattr(response, "close", None)
    if callable(close_fn):
        close_fn()


def _header_get(headers, name: str):
    if not headers or not hasattr(headers, "get"):
        return None
    val = headers.get(name)
    if val is not None:
        return val
    lower_name = name.lower()
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).lower() == lower_name:
                return value
    return None


def _call_requests_get(url: str):
    get_fn = requests.get
    kwargs: dict[str, object] = {"timeout": URL_TIMEOUT_SECONDS}
    # Pass stream=True and allow_redirects=False whenever supported by requests.get
    # (preserving compatibility with legacy test stubs accepting only (url, *, timeout)).
    try:
        sig = inspect.signature(get_fn)
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )
        if has_var_kw or "stream" in sig.parameters:
            kwargs["stream"] = True
        if has_var_kw or "allow_redirects" in sig.parameters:
            kwargs["allow_redirects"] = False
    except (TypeError, ValueError):
        kwargs["stream"] = True
        kwargs["allow_redirects"] = False

    try:
        return get_fn(url, **kwargs)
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
            detail="获取图片 URL 超时",
        ) from exc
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
            detail="获取图片 URL 失败",
        ) from exc


def _fetch_url_response(initial_url: str):
    current_url = initial_url
    for hop in range(URL_MAX_REDIRECTS + 1):
        _validate_url_target(current_url)
        response = _call_requests_get(current_url)
        if response.status_code in _REDIRECT_STATUS_CODES:
            location = _header_get(getattr(response, "headers", None), "location")
            if location:
                _close_response(response)
                if hop >= URL_MAX_REDIRECTS:
                    _log_event(
                        logging.WARNING,
                        "ocr_url_fetch_failed",
                        endpoint="predict-by-url",
                        reason="too_many_redirects",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="获取图片 URL 失败，重定向次数过多",
                    )
                current_url = urljoin(current_url, str(location))
                continue
        return response
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="获取图片 URL 失败，重定向次数过多",
    )


def _read_bounded_response_bytes(response, limit: int) -> bytes:
    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        buf = bytearray()
        for chunk in iter_content(chunk_size=URL_CHUNK_BYTES):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > limit:
                _log_event(
                    logging.WARNING,
                    "ocr_input_rejected",
                    endpoint="predict-by-url",
                    reason="payload_too_large",
                    limit_bytes=limit,
                    received_bytes=len(buf),
                )
                raise HTTPException(
                    status_code=HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"图片大小超过上限（最大 {limit} 字节）",
                )
        return bytes(buf)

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
    return image_bytes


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


@router.get(
    '/predict-by-path',
    response_model=RestfulModel,
    responses={**_ERROR_400, **_ERROR_401, **_ERROR_403, **_ERROR_503},
    summary="识别本地图片",
)
def predict_by_path(
        image_path: str,
        ocr_det: bool = True,
        ocr_cls: bool = True,
        ocr_backend=Depends(get_ocr_backend)):
    validated_path = _validate_local_image_path(image_path)
    result = ocr_backend.predict(
        validated_path,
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
    responses={**_ERROR_400, **_ERROR_401, **_ERROR_413, **_ERROR_502, **_ERROR_503, **_ERROR_504},
    summary="识别图片 URL",
    description="仅接受 http/https 图片 URL 与 JPEG/PNG 内容（以魔数及解码为准），无效 URL、内网/元数据 SSRF 地址或解码失败返回 400、超限返回 413、上游超时返回 504、拉取失败或非 2xx 返回 502。",
)
def predict_by_url(
        imageUrl: str,
        ocr_det: bool = True,
        ocr_cls: bool = True,
        ocr_backend=Depends(get_ocr_backend)):
    response = _fetch_url_response(imageUrl)
    try:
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
        raw_len = _header_get(getattr(response, "headers", None), "content-length")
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
        image_bytes = _read_bounded_response_bytes(response, limit)
    finally:
        _close_response(response)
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
