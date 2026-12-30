from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import get_settings
from app.detector import YoloDetector
from app.events import EventStore
from app.stream_state import CameraFrame, StreamRegistry
from app.zones import Zone


class _FakeTensor:
    def __init__(self, data) -> None:
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


class _FakeBoxesBatch:
    """Mimics Ultralytics Results.boxes with batch tensor attributes."""

    def __init__(self) -> None:
        self.xyxy = _FakeTensor([[10.0, 20.0, 110.0, 220.0], [-5.0, 0.0, 700.0, 500.0]])
        self.cls = _FakeTensor([0.0, 2.0])
        self.conf = _FakeTensor([0.91234, 0.5])
        self.id = _FakeTensor([7.0, 8.0])

    def __iter__(self):
        raise AssertionError("Batch fast-path should not fall back to per-box iteration")


@pytest.mark.unit
def test_zone_aabb_fast_rejection_matches_polygon():
    zone = Zone(
        name="door",
        points=((0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)),
        anchor="center",
    )
    assert zone.contains_normalized(0.4, 0.4) is True
    assert zone.contains_normalized(0.1, 0.4) is False
    assert zone.contains_normalized(0.9, 0.9) is False


@pytest.mark.unit
def test_detector_extract_boxes_uses_batch_fast_path():
    detector = YoloDetector(get_settings())
    result = SimpleNamespace(boxes=_FakeBoxesBatch())
    boxes = detector._extract_boxes(
        result, width=640, height=480, names={0: "person", 2: "car"}, task="detect"
    )
    assert len(boxes) == 2
    assert boxes[0] == {
        "xyxy": [10.0, 20.0, 110.0, 220.0],
        "class_id": 0,
        "label": "person",
        "confidence": 0.9123,
        "track_id": 7,
    }
    assert boxes[1]["xyxy"] == [0.0, 0.0, 640.0, 480.0]
    assert boxes[1]["label"] == "car"
    assert boxes[1]["track_id"] == 8


@pytest.mark.unit
def test_event_store_enables_wal_and_first_seen_index(monkeypatch, tmp_path):
    db_path = tmp_path / "events.db"
    monkeypatch.setenv("EVENT_LOG_ENABLED", "1")
    monkeypatch.setenv("EVENT_DB_PATH", str(db_path))
    store = EventStore(get_settings())
    asyncio.run(
        store.write(
            [
                {
                    "camera_id": "default",
                    "track_id": 1,
                    "label": "person",
                    "first_seen": 100.0,
                    "last_seen": 105.0,
                    "frames": 5,
                    "max_confidence": 0.9,
                    "zones": ["door"],
                }
            ]
        )
    )
    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='sightings'"
            ).fetchall()
        }
    assert str(mode).lower() == "wal"
    assert "idx_sightings_first_seen" in indexes


@pytest.mark.unit
def test_stream_registry_concurrent_fanout_removes_only_dead_viewer():
    class _HealthyViewer:
        def __init__(self) -> None:
            self.json_msgs: list[dict] = []
            self.bytes_msgs: list[bytes] = []

        async def send_json(self, payload: dict) -> None:
            await asyncio.sleep(0)
            self.json_msgs.append(payload)

        async def send_bytes(self, data: bytes) -> None:
            self.bytes_msgs.append(data)

    class _DeadViewer:
        async def send_json(self, payload: dict) -> None:
            raise RuntimeError("broken pipe")

        async def send_bytes(self, data: bytes) -> None:
            raise RuntimeError("broken pipe")

    async def _run() -> None:
        registry = StreamRegistry(get_settings())
        healthy = _HealthyViewer()
        dead = _DeadViewer()
        await registry.add_viewer(healthy)
        await registry.add_viewer(dead)

        frame = CameraFrame(frame_id=1, jpeg=b"\xff\xd8\xff\xd9", received_at=1.0)
        await registry.publish_detection(frame, {"frame_id": 1, "boxes": []})

        assert len(healthy.json_msgs) == 1
        assert len(healthy.bytes_msgs) == 1
        assert healthy in registry.viewer_clients
        assert dead not in registry.viewer_clients

    asyncio.run(_run())


@pytest.mark.unit
def test_detector_png_data_url_encodes_valid_png():
    detector = YoloDetector(get_settings())
    url = detector._png_data_url(np.zeros((16, 16, 3), dtype="uint8"), np)
    assert url.startswith("data:image/png;base64,")
