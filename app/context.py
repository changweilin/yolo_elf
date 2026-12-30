from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException

from app.alerts import AlertEngine
from app.auth import AuthGuard
from app.colab_client import ColabGpuClient, ColabGpuError
from app.config import Settings, get_settings
from app.detector import DetectionError, YoloDetector
from app.events import EventStore, SightingAggregator
from app.recordings import RecordingStore
from app.remote_storage import RemoteStorage
from app.stream_state import StreamRegistry
from app.vlm import VlmEngine
from app.zones import ZoneEngine


@dataclass
class AppContext:
    """Explicit dependency container for YOLO Elf routes and background workers."""

    settings: Settings
    detector: YoloDetector
    vlm_engine: VlmEngine
    colab_client: ColabGpuClient
    registry: StreamRegistry
    recording_store: RecordingStore
    remote_storage: RemoteStorage
    alert_engine: AlertEngine
    zone_engine: ZoneEngine
    event_store: EventStore
    sightings: SightingAggregator
    auth_guard: AuthGuard

    @classmethod
    def build(cls, settings: Settings | None = None) -> AppContext:
        resolved = settings or get_settings()
        return cls(
            settings=resolved,
            detector=YoloDetector(resolved),
            vlm_engine=VlmEngine(resolved),
            colab_client=ColabGpuClient(resolved),
            registry=StreamRegistry(resolved),
            recording_store=RecordingStore(resolved),
            remote_storage=RemoteStorage(resolved),
            alert_engine=AlertEngine(resolved),
            zone_engine=ZoneEngine(resolved),
            event_store=EventStore(resolved),
            sightings=SightingAggregator(),
            auth_guard=AuthGuard(resolved),
        )

    def attach_to_app(self, api: FastAPI) -> None:
        api.state.settings = self.settings
        api.state.detector = self.detector
        api.state.vlm_engine = self.vlm_engine
        api.state.colab_client = self.colab_client
        api.state.registry = self.registry
        api.state.recording_store = self.recording_store
        api.state.remote_storage = self.remote_storage
        api.state.alert_engine = self.alert_engine
        api.state.zone_engine = self.zone_engine
        api.state.event_store = self.event_store
        api.state.sightings = self.sightings
        api.state.auth_guard = self.auth_guard

    def resolve_camera(self, camera_id: str | None) -> str:
        """Map an optional ``camera_id`` query param onto a configured camera."""
        try:
            return self.registry.resolve_camera_id(camera_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def run_detect_frame(self, jpeg: bytes, frame_id: int, tracker_key: str | None) -> dict[str, Any]:
        if self.colab_client.enabled:
            try:
                return self.colab_client.detect(
                    jpeg,
                    frame_id,
                    task=self.detector.task,
                    conf=self.detector._conf_thresh,
                    imgsz=self.detector._img_size,
                )
            except ColabGpuError as exc:
                if not self.colab_client.fallback_local:
                    raise DetectionError(str(exc)) from exc
        return self.detector.detect(jpeg, frame_id, tracker_key)

    def run_vlm_frame(self, jpeg: bytes) -> dict[str, Any]:
        if self.colab_client.allow_vlm:
            classes = self.detector._classes
            try:
                return self.colab_client.analyze_vlm(
                    jpeg,
                    mode="open_vocab" if classes else "od",
                    prompt=", ".join(classes),
                )
            except ColabGpuError:
                if not self.colab_client.fallback_local:
                    raise
        return self.vlm_engine.analyze(jpeg)

    async def status_payload(self, camera_id: str | None = None) -> dict[str, Any]:
        status = await self.registry.snapshot(self.detector.status())
        status["recordings"] = await self.recording_store.snapshot()
        status["remote_storage"] = await self.remote_storage.snapshot()
        status["alerts"] = await self.alert_engine.snapshot()
        status["zones"] = self.zone_engine.snapshot(camera_id)
        status["events"] = {
            **self.event_store.snapshot(),
            "active_sightings": self.sightings.active_count,
        }
        status["vlm"] = self.vlm_engine.status()
        status["colab"] = self.colab_client.status()
        return status

    def close(self) -> None:
        self.colab_client.close()
