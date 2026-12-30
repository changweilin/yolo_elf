from __future__ import annotations

import asyncio
import time

from app.context import AppContext
from app.detector import DetectionError, detection_error_payload


async def detection_worker(ctx: AppContext) -> None:
    """Single GPU worker serializing detection across all cameras round-robin."""
    while True:
        camera_id, frame = await ctx.registry.next_frame()
        processing_started_at = time.time()
        try:
            detection = await asyncio.to_thread(
                ctx.run_detect_frame,
                frame.jpeg,
                frame.frame_id,
                ctx.registry.tracker_key(camera_id),
            )
        except DetectionError as exc:
            detection = detection_error_payload(frame.frame_id, str(exc))
        except Exception as exc:
            detection = detection_error_payload(
                frame.frame_id, f"Unexpected detector error: {exc}"
            )

        detection["camera_id"] = camera_id
        # Tag boxes with ROI zones before viewers, recordings, and alerts consume them.
        ctx.zone_engine.annotate(detection, camera_id)
        ctx.sightings.observe(detection, time.time(), camera_id)
        await ctx.registry.publish_detection(frame, detection, processing_started_at, camera_id)
        await ctx.remote_storage.submit(frame, detection)
        events = await ctx.alert_engine.process(frame, detection, camera_id)
        if events:
            await ctx.registry.broadcast_alert(events)


async def vlm_worker(ctx: AppContext) -> None:
    """Additive slow-cadence VLM channel sampling each camera's newest processed frame."""
    interval = ctx.settings.vlm_interval_sec
    while True:
        await asyncio.sleep(interval)
        for camera_id in ctx.registry.camera_ids:
            frame = ctx.registry.latest_frame(camera_id)
            if frame is None:
                continue
            try:
                result = await asyncio.to_thread(ctx.run_vlm_frame, frame.jpeg)
            except Exception:
                # VlmError is recorded in vlm_engine.status(); skip this tick.
                continue
            await ctx.registry.broadcast_vlm(
                camera_id,
                {
                    "type": "vlm",
                    "camera_id": camera_id,
                    "frame_id": frame.frame_id,
                    **result,
                },
            )


async def event_flush_worker(ctx: AppContext) -> None:
    """Periodically finalize expired tracks and batch-write sightings to SQLite."""
    interval = min(2.0, ctx.settings.event_expiry_sec)
    while True:
        await asyncio.sleep(interval)
        expired = ctx.sightings.take_expired(time.time(), ctx.settings.event_expiry_sec)
        await ctx.event_store.write(expired)
