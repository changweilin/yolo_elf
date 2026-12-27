from __future__ import annotations

import io
import json
import pytest

from app.colab_client import ColabGpuClient, ColabGpuError, validate_colab_url
from app.config import get_settings


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


class _FakeOpener:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_request = None

    def open(self, req, timeout=None):  # noqa: ANN001
        self.last_request = req
        return _FakeResponse(self.payload)


def test_colab_disabled_by_default():
    settings = get_settings()
    client = ColabGpuClient(settings)
    assert client.enabled is False
    assert client.health() == {"status": "disabled"}
    with pytest.raises(ColabGpuError):
        client.detect(b"\xff\xd8\xff", 1)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://example.trycloudflare.com",
        "https://localhost/v1/infer",
        "https://127.0.0.1/v1/infer",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/v1/infer",
        "https://user:pass@example.trycloudflare.com",
        "https://example.trycloudflare.com/?token=leak",
    ],
)
def test_validate_colab_url_ssrf_guard(bad_url: str):
    with pytest.raises(ValueError):
        validate_colab_url(bad_url)


def test_colab_requires_token_and_redacts_repr(monkeypatch):
    monkeypatch.setenv("COLAB_GPU_ENABLED", "1")
    monkeypatch.setenv("COLAB_GPU_URL", "https://demo-worker.trycloudflare.com")
    with pytest.raises(ValueError, match="COLAB_GPU_TOKEN"):
        ColabGpuClient(get_settings())

    monkeypatch.setenv("COLAB_GPU_TOKEN", "super-secret-token-xyz")
    client = ColabGpuClient(get_settings())
    assert "super-secret-token-xyz" not in repr(client)
    assert "token='***'" in repr(client)
    assert "super-secret-token-xyz" not in json.dumps(client.status())


def test_colab_detect_sends_bearer_auth_and_parses_boxes(monkeypatch):
    monkeypatch.setenv("COLAB_GPU_ENABLED", "1")
    monkeypatch.setenv("COLAB_GPU_URL", "https://demo-worker.trycloudflare.com/")
    monkeypatch.setenv("COLAB_GPU_TOKEN", "tok-123")
    opener = _FakeOpener(
        {
            "frame_id": 7,
            "width": 640,
            "height": 480,
            "inference_ms": 18.4,
            "boxes": [
                {
                    "xyxy": [10.0, 20.0, 100.0, 200.0],
                    "class_id": 0,
                    "label": "person",
                    "confidence": 0.91,
                    "track_id": None,
                }
            ],
        }
    )
    client = ColabGpuClient(get_settings(), opener=opener)
    res = client.detect(b"\xff\xd8\xff\xd9", 7, task="detect", conf=0.3, imgsz=640)
    assert res["frame_id"] == 7
    assert len(res["boxes"]) == 1
    assert opener.last_request.get_header("Authorization") == "Bearer tok-123"
    assert opener.last_request.full_url == "https://demo-worker.trycloudflare.com/v1/infer"
