"""Opt-in Google Colab GPU remote inference client for YOLO Elf.

Privacy & security invariants (CLAUDE.md):
- Disabled by default (`COLAB_GPU_ENABLED=false`); frames stay on the host unless
  explicitly enabled via environment variables.
- Outbound URL and Bearer token are env-var only (never runtime-mutable).
- Strict SSRF guard: requires `https://`, rejects userinfo (`@`), query-string
  tokens, private/loopback/link-local IPs, and HTTP redirects.
- Zero `torch` / `ultralytics` imports so CI (`requirements-ci.txt`) stays fast.
"""

from __future__ import annotations

import ipaddress
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from app.config import Settings

try:
    import httpx
except ImportError:  # pragma: no cover - optional fallback when httpx is absent
    httpx = None  # type: ignore[assignment]


class ColabGpuError(RuntimeError):
    """Raised when Colab GPU remote inference fails or is misconfigured."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        raise ColabGpuError(f"Colab GPU endpoint returned unexpected redirect ({code})")


_SENSITIVE_QUERY_KEYS = frozenset({"token", "key", "api_key", "apikey", "auth", "secret"})


def validate_colab_url(raw_url: str) -> str:
    """Validate an outbound Colab GPU endpoint URL with SSRF protections."""
    url = raw_url.strip()
    if not url:
        raise ValueError("COLAB_GPU_URL must be set when COLAB_GPU_ENABLED is true")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"COLAB_GPU_URL must use https:// scheme, got {parsed.scheme!r}")
    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise ValueError("COLAB_GPU_URL must not contain embedded credentials")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("COLAB_GPU_URL must include a hostname")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError(f"COLAB_GPU_URL host {host!r} is blocked by SSRF guard")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    ):
        raise ValueError(f"COLAB_GPU_URL IP {host!r} is blocked by SSRF guard")
    if parsed.query:
        for key, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
            if key.lower() in _SENSITIVE_QUERY_KEYS:
                raise ValueError("COLAB_GPU_URL must not include credentials in query string")
    return url.rstrip("/")


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "image/jpeg",
) -> tuple[bytes, str]:
    boundary = f"----YoloElfColab{secrets.token_hex(12)}"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class ColabGpuClient:
    """Thin HTTPS client for offloading YOLO/VLM inference to a Colab GPU worker."""

    def __init__(self, settings: Settings, *, opener: urllib.request.OpenerDirector | None = None) -> None:
        self._enabled = bool(settings.colab_gpu_enabled)
        self._timeout = float(settings.colab_gpu_timeout_sec)
        self._allow_vlm = bool(settings.colab_gpu_allow_vlm)
        self._fallback_local = bool(settings.colab_gpu_fallback_local)
        self._url = ""
        self._token = ""
        self._custom_opener = opener is not None
        self._opener = opener or urllib.request.build_opener(_NoRedirectHandler())
        self._http_client: Any = (
            httpx.Client(timeout=self._timeout, follow_redirects=False)
            if (not self._custom_opener and httpx is not None)
            else None
        )
        if self._enabled:
            self._url = validate_colab_url(settings.colab_gpu_url)
            token = settings.colab_gpu_token.strip()
            if not token:
                raise ValueError("COLAB_GPU_TOKEN must be set when COLAB_GPU_ENABLED is true")
            self._token = token

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()

    def __repr__(self) -> str:
        masked = "***" if self._token else ""
        return (
            f"ColabGpuClient(enabled={self._enabled!r}, "
            f"url={self._url!r}, token={masked!r})"
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def allow_vlm(self) -> bool:
        return self._enabled and self._allow_vlm

    @property
    def fallback_local(self) -> bool:
        return self._fallback_local

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "url": self._url if self._enabled else "",
            "token_configured": bool(self._token),
            "timeout_sec": self._timeout,
            "allow_vlm": self.allow_vlm,
            "fallback_local": self._fallback_local,
        }

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _request_json(self, req: urllib.request.Request) -> dict[str, Any]:
        if self._http_client is not None:
            try:
                resp = self._http_client.request(
                    req.get_method(),
                    req.full_url,
                    content=req.data,
                    headers=dict(req.header_items()),
                )
            except Exception as exc:
                raise ColabGpuError(f"Colab GPU request failed: {type(exc).__name__}") from exc
            if 300 <= resp.status_code < 400:
                raise ColabGpuError(f"Colab GPU endpoint returned unexpected redirect ({resp.status_code})")
            if resp.status_code >= 400:
                raise ColabGpuError(f"Colab GPU HTTP error ({resp.status_code})")
            raw = resp.text
        else:
            try:
                with self._opener.open(req, timeout=self._timeout) as resp:
                    raw = resp.read().decode("utf-8")
            except ColabGpuError:
                raise
            except urllib.error.HTTPError as exc:
                raise ColabGpuError(f"Colab GPU HTTP error ({exc.code})") from exc
            except Exception as exc:
                raise ColabGpuError(f"Colab GPU request failed: {type(exc).__name__}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ColabGpuError("Colab GPU returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise ColabGpuError("Colab GPU response must be a JSON object")
        return data

    def health(self) -> dict[str, Any]:
        if not self._enabled:
            return {"status": "disabled"}
        req = urllib.request.Request(
            f"{self._url}/health",
            headers=self._headers(),
            method="GET",
        )
        return self._request_json(req)

    def detect(
        self,
        jpeg_bytes: bytes,
        frame_id: int,
        *,
        task: str = "detect",
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> dict[str, Any]:
        if not self._enabled:
            raise ColabGpuError("Colab GPU client is disabled")
        body, content_type = _encode_multipart(
            fields={
                "task": str(task),
                "conf": str(conf),
                "imgsz": str(imgsz),
                "frame_id": str(frame_id),
            },
            file_field="image",
            filename="frame.jpg",
            file_bytes=jpeg_bytes,
        )
        req = urllib.request.Request(
            f"{self._url}/v1/infer",
            data=body,
            headers=self._headers(content_type),
            method="POST",
        )
        payload = self._request_json(req)
        payload.setdefault("frame_id", frame_id)
        payload.setdefault("boxes", [])
        return payload

    def analyze_vlm(
        self,
        jpeg_bytes: bytes,
        *,
        mode: str = "od",
        prompt: str = "",
    ) -> dict[str, Any]:
        if not self.allow_vlm:
            raise ColabGpuError("Colab GPU VLM offloading is disabled")
        body, content_type = _encode_multipart(
            fields={"mode": mode, "prompt": prompt},
            file_field="image",
            filename="frame.jpg",
            file_bytes=jpeg_bytes,
        )
        req = urllib.request.Request(
            f"{self._url}/v1/vlm",
            data=body,
            headers=self._headers(content_type),
            method="POST",
        )
        return self._request_json(req)
