from __future__ import annotations

import numpy as np
import pytest

from app.context import AppContext
from app.detector_postprocess import (
    clamp_xyxy,
    encode_depth_raster,
    encode_semantic_raster,
)


@pytest.mark.unit
def test_app_context_builds_and_closes_cleanly():
    ctx = AppContext.build()
    assert ctx.settings is not None
    assert ctx.detector is not None
    assert ctx.colab_client.enabled is False
    assert ctx.resolve_camera(None) == ctx.registry.default_camera_id
    ctx.close()


@pytest.mark.unit
def test_semantic_raster_uses_cached_palette_and_legend():
    class_map = np.array([[0, 1], [1, 3]], dtype="int32")
    payload = encode_semantic_raster(
        class_map, names={0: "bg", 1: "road", 3: "car"}, np=np, max_size=64
    )
    assert payload["kind"] == "semantic"
    assert payload["png"].startswith("data:image/png;base64,")
    assert [entry["label"] for entry in payload["legend"]] == ["bg", "road", "car"]


@pytest.mark.unit
def test_depth_raster_reports_metric_bounds_and_handles_nan():
    depth = np.array([[1.5, np.nan], [3.25, 5.0]], dtype="float32")
    payload = encode_depth_raster(depth, np=np, max_size=64)
    assert payload["kind"] == "depth"
    assert payload["min_m"] == 1.5
    assert payload["max_m"] == 5.0
    assert payload["png"].startswith("data:image/png;base64,")


@pytest.mark.unit
def test_postprocess_clamp_xyxy_orders_and_clips():
    assert clamp_xyxy([200.0, 150.0, -10.0, 300.0], width=100, height=200) == [
        0.0,
        150.0,
        100.0,
        200.0,
    ]
