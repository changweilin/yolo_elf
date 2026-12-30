from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles

from app.auth import COOKIE_NAME
from app.config import Settings
from app.context import AppContext
from app.metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE, render_metrics
from app.recordings import recording_storage_mode
from app.stream_state import StreamRegistry
from app.workers import detection_worker, event_flush_worker, vlm_worker

# Private close code (4000-4999 is reserved for applications) telling a client
# its camera_id is not in the CAMERAS allowlist. Distinct from 1008, which the
# pages treat as "session expired, go log in".
UNKNOWN_CAMERA_CLOSE_CODE = 4404

# Paths reachable without a session so the login flow can bootstrap.
_AUTH_EXEMPT_PATHS = frozenset({"/login", "/api/login", "/api/logout", "/health", "/favicon.ico"})


async def _apply_camera_text(registry: StreamRegistry, camera_id: str, text: str) -> bool:
    """Handle a text frame from the phone. Returns True if it was a known message."""
    try:
        message = json.loads(text)
    except (ValueError, TypeError):
        return False
    if not isinstance(message, dict) or message.get("type") != "client_state":
        return False
    await registry.set_camera_state(
        message.get("storage_mode"), message.get("recording"), camera_id
    )
    return True


def _is_auth_exempt(path: str) -> bool:
    return path in _AUTH_EXEMPT_PATHS or path.startswith("/static/")


def _safe_next(target: str | None) -> str:
    # Local paths only, never a scheme/host, to avoid an open redirect.
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return "/"


def create_app(settings: Settings | None = None) -> FastAPI:
    ctx = AppContext.build(settings)

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        ctx.attach_to_app(api)
        if ctx.settings.yolo_warmup:
            await asyncio.to_thread(ctx.detector.warmup)
        await ctx.remote_storage.start()
        await ctx.alert_engine.start()
        worker = asyncio.create_task(detection_worker(ctx))
        flusher = (
            asyncio.create_task(event_flush_worker(ctx))
            if ctx.settings.event_log_enabled
            else None
        )
        vlm_task = None
        if ctx.settings.vlm_enabled:
            asyncio.create_task(asyncio.to_thread(ctx.vlm_engine.preload))
            vlm_task = asyncio.create_task(vlm_worker(ctx))
        try:
            yield
        finally:
            for task in (worker, vlm_task, flusher):
                if task is None:
                    continue
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            if flusher is not None:
                await ctx.event_store.write(ctx.sightings.take_all())
            await ctx.remote_storage.stop()
            await ctx.alert_engine.stop()
            ctx.close()

    api = FastAPI(title="YOLO Elf", version="0.1.0", lifespan=lifespan)
    api.mount("/static", StaticFiles(directory=ctx.settings.static_dir), name="static")

    def _set_session_cookie(response: JSONResponse, request: Request) -> None:
        response.set_cookie(
            COOKIE_NAME,
            ctx.auth_guard.issue_cookie(),
            max_age=ctx.auth_guard.ttl,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
            path="/",
        )

    @api.middleware("http")
    async def enforce_auth(request: Request, call_next):
        if ctx.auth_guard.enabled and not _is_auth_exempt(request.url.path):
            if not ctx.auth_guard.request_ok(request):
                if request.method == "GET" and "text/html" in request.headers.get(
                    "accept", ""
                ):
                    return RedirectResponse(f"/login?next={_safe_next(request.url.path)}")
                return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    def _page(filename: str) -> FileResponse:
        return FileResponse(
            ctx.settings.static_dir / filename,
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/login")
    async def login_page() -> FileResponse:
        return _page("login.html")

    @api.post("/api/login")
    async def api_login(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = None
        token = body.get("token") if isinstance(body, dict) else None
        if not ctx.auth_guard.verify_credential(token):
            raise HTTPException(status_code=401, detail="Invalid token")
        response = JSONResponse({"status": "ok"})
        _set_session_cookie(response, request)
        return response

    @api.post("/api/logout")
    async def api_logout() -> JSONResponse:
        response = JSONResponse({"status": "ok"})
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    @api.get("/")
    async def root() -> RedirectResponse:
        return RedirectResponse("/phone")

    @api.get("/phone")
    async def phone() -> FileResponse:
        return _page("phone.html")

    @api.get("/recorder")
    async def recorder() -> FileResponse:
        return _page("phone.html")

    @api.get("/viewer")
    async def viewer() -> FileResponse:
        return _page("viewer.html")

    @api.get("/settings")
    async def settings_page() -> FileResponse:
        return _page("settings.html")

    @api.get("/history")
    async def history_page() -> FileResponse:
        return _page("history.html")

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/api/status")
    async def api_status(camera_id: str | None = None) -> dict[str, Any]:
        return await ctx.status_payload(ctx.resolve_camera(camera_id))

    @api.get("/metrics")
    async def metrics() -> PlainTextResponse:
        if not ctx.settings.metrics_enabled:
            raise HTTPException(status_code=404, detail="Metrics are disabled")
        return PlainTextResponse(
            render_metrics(await ctx.status_payload()), media_type=METRICS_CONTENT_TYPE
        )

    @api.post("/api/detector/mode")
    async def api_detector_mode(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        mode = body.get("mode") if isinstance(body, dict) else None
        try:
            ctx.detector.set_mode(mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Detection mode is invalid") from exc
        asyncio.create_task(asyncio.to_thread(ctx.detector.preload))
        return {"type": "detector_mode", "detector": ctx.detector.status()}

    @api.post("/api/detector/task")
    async def api_detector_task(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        task = body.get("task") if isinstance(body, dict) else None
        tasks = body.get("tasks") if isinstance(body, dict) else None
        try:
            if tasks is not None:
                ctx.detector.set_tasks(tasks)
            else:
                ctx.detector.set_task(task)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        asyncio.create_task(asyncio.to_thread(ctx.detector.preload))
        return {"type": "detector_task", "detector": ctx.detector.status()}

    @api.get("/api/detector/config")
    async def api_detector_config_get() -> dict[str, Any]:
        return {"type": "detector_config", "detector": ctx.detector.status()}

    @api.post("/api/detector/config")
    async def api_detector_config(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Detector config is invalid")
        try:
            ctx.detector.update_config(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        asyncio.create_task(asyncio.to_thread(ctx.detector.preload))
        return {"type": "detector_config", "detector": ctx.detector.status()}

    @api.get("/api/alerts")
    async def api_alerts_get() -> dict[str, Any]:
        return {"type": "alerts", "alerts": await ctx.alert_engine.snapshot()}

    @api.post("/api/alerts")
    async def api_alerts_set(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        rules = body.get("rules") if isinstance(body, dict) else body
        try:
            await ctx.alert_engine.set_rules(rules)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"type": "alerts", "alerts": await ctx.alert_engine.snapshot()}

    @api.get("/api/events")
    async def api_events(
        limit: int = 100,
        since: float | None = None,
        until: float | None = None,
        label: str | None = None,
        zone: str | None = None,
        camera_id: str | None = None,
    ) -> dict[str, Any]:
        events = await ctx.event_store.query(
            limit=limit,
            since=since,
            until=until,
            label=label,
            zone=zone,
            camera_id=ctx.resolve_camera(camera_id) if camera_id else None,
        )
        return {"type": "events", "events": events, "count": len(events)}

    @api.get("/api/cameras")
    async def api_cameras() -> dict[str, Any]:
        status = await ctx.registry.snapshot()
        return {
            "type": "cameras",
            "cameras": ctx.registry.public_cameras(),
            "default_camera_id": ctx.registry.default_camera_id,
            "multi_camera": ctx.registry.multi_camera,
            "streams": status["cameras"],
        }

    @api.post("/api/camera/recording")
    async def api_camera_recording(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Recording command is invalid")
        action = str(body.get("action") or "").strip().lower()
        if action not in ("start", "stop"):
            raise HTTPException(
                status_code=400, detail=f"Recording action must be start or stop, got {action!r}"
            )
        camera_id = ctx.resolve_camera(body.get("camera_id"))
        delivered = await ctx.registry.send_camera_command(
            camera_id, {"type": "command", "action": f"record_{action}"}
        )
        if not delivered:
            raise HTTPException(
                status_code=409, detail=f"No recorder is connected for camera {camera_id!r}"
            )
        return {"type": "camera_command", "camera_id": camera_id, "action": action}

    @api.get("/api/zones")
    async def api_zones_get(camera_id: str | None = None) -> dict[str, Any]:
        return {"type": "zones", "zones": ctx.zone_engine.snapshot(ctx.resolve_camera(camera_id))}

    @api.post("/api/zones")
    async def api_zones_set(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = None
        zones = body.get("zones") if isinstance(body, dict) else body
        camera_id = ctx.resolve_camera(body.get("camera_id") if isinstance(body, dict) else None)
        try:
            ctx.zone_engine.set_zones(zones, camera_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"type": "zones", "zones": ctx.zone_engine.snapshot(camera_id)}

    @api.post("/api/recordings")
    async def api_recordings(request: Request) -> dict[str, Any]:
        storage_mode = recording_storage_mode(
            request.headers.get("x-yolo-elf-storage-mode")
        )
        wants_remote = storage_mode in {"remote", "both"}
        if wants_remote and not ctx.remote_storage.recordings_enabled:
            raise HTTPException(
                status_code=400,
                detail="Remote recording storage is not configured",
            )

        recording = await ctx.recording_store.save_request(request, storage_mode)
        remote_result = (
            await ctx.remote_storage.submit_recording(recording)
            if wants_remote
            else {"status": "skipped", "endpoint_configured": False}
        )
        return {
            "type": "recording",
            "recording": recording.public_payload(),
            "remote_storage": remote_result,
        }

    @api.post("/api/recordings/{recording_id}/metadata")
    async def api_recording_metadata(recording_id: str, request: Request) -> dict[str, Any]:
        storage_mode = recording_storage_mode(
            request.headers.get("x-yolo-elf-storage-mode")
        )
        wants_remote = storage_mode in {"remote", "both"}
        if wants_remote and not ctx.remote_storage.recordings_enabled:
            raise HTTPException(
                status_code=400,
                detail="Remote recording storage is not configured",
            )

        metadata = await request.json()
        if not isinstance(metadata, dict):
            raise HTTPException(status_code=400, detail="Recording metadata is invalid")

        return {
            "type": "recording_metadata",
            "metadata": await ctx.recording_store.save_metadata(
                recording_id, metadata, storage_mode
            ),
        }

    @api.get("/api/recordings/{recording_id}")
    async def api_recording(recording_id: str) -> FileResponse:
        path, media_type = ctx.recording_store.resolve(recording_id)
        return FileResponse(path, media_type=media_type, filename=path.name)

    @api.get("/api/recordings/{recording_id}/metadata")
    async def api_recording_metadata_file(recording_id: str) -> FileResponse:
        path = ctx.recording_store.resolve_metadata(recording_id)
        return FileResponse(path, media_type="application/json", filename=path.name)

    @api.websocket("/ws/camera")
    async def camera_socket(websocket: WebSocket, camera_id: str | None = None) -> None:
        if ctx.auth_guard.enabled and not ctx.auth_guard.websocket_ok(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            resolved_camera_id = ctx.registry.resolve_camera_id(camera_id)
        except ValueError as exc:
            await websocket.send_json(
                {"type": "error", "message": str(exc), "retryable": False, "fatal": True}
            )
            await websocket.close(code=UNKNOWN_CAMERA_CLOSE_CODE)
            return
        channel = ctx.registry.channel(resolved_camera_id)
        await ctx.registry.set_camera(websocket, resolved_camera_id)
        await websocket.send_json(
            {
                "type": "config",
                "camera_id": resolved_camera_id,
                "display_name": channel.display_name,
                "cameras": ctx.registry.public_cameras(),
                "capture": {
                    "width": ctx.settings.capture_width,
                    "height": ctx.settings.capture_height,
                    "fps": ctx.settings.frame_fps,
                    "jpeg_quality": ctx.settings.jpeg_quality,
                    "max_frame_bytes": ctx.settings.max_frame_bytes,
                },
                "detector": ctx.detector.status(),
                "recording": {
                    "enabled": ctx.settings.recording_enabled,
                    "max_bytes": ctx.settings.recording_max_bytes,
                    "remote_upload_enabled": ctx.remote_storage.recordings_enabled,
                    "storage_modes": ["remote", "local", "both"],
                },
            }
        )
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    try:
                        await ctx.registry.submit_frame(message["bytes"], resolved_camera_id)
                    except ValueError as exc:
                        await websocket.send_json(
                            {"type": "error", "message": str(exc), "retryable": True}
                        )
                elif message.get("text") is not None:
                    if not await _apply_camera_text(
                        ctx.registry, resolved_camera_id, message["text"]
                    ):
                        await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            await ctx.registry.clear_camera(websocket, resolved_camera_id)

    @api.websocket("/ws/viewer")
    async def viewer_socket(websocket: WebSocket, camera_id: str | None = None) -> None:
        if ctx.auth_guard.enabled and not ctx.auth_guard.websocket_ok(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            subscription = ctx.registry.resolve_camera_id(camera_id) if camera_id else None
        except ValueError as exc:
            await websocket.send_json(
                {"type": "error", "message": str(exc), "retryable": False, "fatal": True}
            )
            await websocket.close(code=UNKNOWN_CAMERA_CLOSE_CODE)
            return
        await ctx.registry.add_viewer(websocket, subscription)
        await websocket.send_json(
            {"type": "status", "status": await ctx.status_payload(subscription)}
        )
        if not await ctx.registry.send_latest_to_viewer(websocket):
            await ctx.registry.remove_viewer(websocket)
            return
        try:
            while True:
                await websocket.receive_text()
                await websocket.send_json(
                    {"type": "status", "status": await ctx.status_payload(subscription)}
                )
        except WebSocketDisconnect:
            pass
        finally:
            await ctx.registry.remove_viewer(websocket)

    return api


app = create_app()
