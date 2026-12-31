"""Klien HTTP untuk API prediksi (GET /health dan POST /predict)."""

import math
import os
from dataclasses import dataclass

import requests

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_TIMEOUT = 30.0
HEALTH_TIMEOUT = 3.0


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    hand_detected: bool | None = None   # None: API lama yang belum memeriksa keberadaan tangan


class ApiError(Exception):
    """Kegagalan memanggil API. `code` menentukan pesan yang ditampilkan UI."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


# Status HTTP -> kode galat. Status 4xx lain dianggap berkas ditolak.
STATUS_CODES = {
    401: "server_error",
    403: "server_error",
    404: "server_error",
    405: "server_error",
    413: "too_large",
    415: "bad_type",
    429: "busy",
    502: "unreachable",
    503: "not_ready",
    504: "timeout",
}


def api_url() -> str:
    return (os.environ.get("API_URL") or DEFAULT_API_URL).rstrip("/")


def api_timeout() -> float:
    try:
        value = float(os.environ.get("API_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if math.isfinite(value) and value > 0 else DEFAULT_TIMEOUT


def _request(method: str, path: str, timeout: float, **kwargs) -> requests.Response:
    try:
        response = requests.request(method, api_url() + path, timeout=timeout, **kwargs)
    except requests.Timeout as exc:
        raise ApiError("timeout", str(exc)) from exc
    except requests.RequestException as exc:
        raise ApiError("unreachable", str(exc)) from exc

    if response.ok:
        return response
    status = response.status_code
    code = STATUS_CODES.get(status, "rejected" if 400 <= status < 500 else "server_error")
    raise ApiError(code, _error_detail(response))


def _error_detail(response: requests.Response) -> str:
    """Ambil `detail` dari galat FastAPI; bentuknya string atau daftar objek validasi."""
    prefix = f"HTTP {response.status_code}"
    try:
        body = response.json()
    except ValueError:
        return prefix
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return f"{prefix}: {detail}" if detail else prefix


def check_health() -> None:
    """Selesai tanpa galat bila API siap; selain itu melempar ApiError."""
    _request("GET", "/health", timeout=HEALTH_TIMEOUT)


def predict(data: bytes, filename: str, mime_type: str) -> Prediction:
    response = _request(
        "POST", "/predict", timeout=api_timeout(), files={"file": (filename, data, mime_type)}
    )
    try:
        body = response.json()
        result = Prediction(
            label=str(body["label"]),
            confidence=float(body["confidence"]),
            probabilities={str(k): float(v) for k, v in body["probabilities"].items()},
            hand_detected=body.get("hand_detected"),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ApiError("bad_response", repr(exc)) from exc
    if not isinstance(result.hand_detected, bool | None):
        raise ApiError("bad_response", "hand_detected is not a boolean")
    values = [result.confidence, *result.probabilities.values()]
    if not result.probabilities or not all(0 <= v <= 1 for v in values):
        raise ApiError("bad_response", "probability outside 0..1")
    return result
