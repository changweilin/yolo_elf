"""Pure, torch-free geometry and raster encoding helpers for YOLO Elf."""

from __future__ import annotations

import base64
import colorsys
import io
from typing import Any

_SEMANTIC_PALETTE_CACHE: Any = None


def class_color(class_id: int) -> tuple[int, int, int]:
    """Stable, golden-ratio spaced RGB colour for a semantic class index."""
    hue = (class_id * 0.61803398875) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return (int(red * 255), int(green * 255), int(blue * 255))


def _semantic_palette(size: int, np: Any) -> Any:
    """Return a cached uint8 RGB lookup table of at least ``size`` entries."""
    global _SEMANTIC_PALETTE_CACHE
    needed = max(1, int(size))
    if _SEMANTIC_PALETTE_CACHE is not None and _SEMANTIC_PALETTE_CACHE.shape[0] >= needed:
        return _SEMANTIC_PALETTE_CACHE
    palette = np.zeros((needed, 3), dtype="uint8")
    start = 0
    if _SEMANTIC_PALETTE_CACHE is not None:
        start = _SEMANTIC_PALETTE_CACHE.shape[0]
        palette[:start] = _SEMANTIC_PALETTE_CACHE
    for class_id in range(start, needed):
        palette[class_id] = class_color(class_id)
    _SEMANTIC_PALETTE_CACHE = palette
    return palette


def clamp_xyxy(xyxy: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    x1 = max(0.0, min(float(width), x1))
    x2 = max(0.0, min(float(width), x2))
    y1 = max(0.0, min(float(height), y1))
    y2 = max(0.0, min(float(height), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def box_track_id(box: Any) -> int | None:
    """Return the tracker id for a single result box, or ``None`` when absent."""
    box_id = getattr(box, "id", None)
    if box_id is None:
        return None
    try:
        return int(box_id[0].detach().cpu().item())
    except Exception:
        return None


def detection_error_payload(frame_id: int, message: str) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "width": 0,
        "height": 0,
        "inference_ms": 0.0,
        "boxes": [],
        "error": message,
    }


def encode_png_data_url(array: Any, max_size: int) -> str:
    from PIL import Image

    image = Image.fromarray(array)
    long_edge = max(image.size)
    if long_edge > max_size:
        scale = max_size / float(long_edge)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.NEAREST,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_semantic_raster(
    data: Any, names: dict[int, str], np: Any, max_size: int
) -> dict[str, Any]:
    """Colourise a class-index map with a cached per-class RGB LUT."""
    classes = data.astype("int32")
    present = [int(value) for value in np.unique(classes)]
    max_class = max(0, int(classes.max()))
    palette = _semantic_palette(max_class + 1, np)
    rgb = palette[np.clip(classes, 0, palette.shape[0] - 1)]
    return {
        "kind": "semantic",
        "png": encode_png_data_url(rgb, max_size),
        "legend": [
            {
                "class_id": class_id,
                "label": names.get(class_id, str(class_id)),
                "color": list(class_color(class_id)),
            }
            for class_id in present
        ],
    }


def encode_depth_raster(data: Any, np: Any, max_size: int) -> dict[str, Any]:
    """Normalise metres to a 32-level 0-255 grayscale ramp, reporting real min/max."""
    depth = data.astype("float32")
    finite = np.isfinite(depth)
    if not bool(finite.any()):
        return {"kind": "depth", "png": "", "min_m": None, "max_m": None}
    valid = depth[finite]
    low = float(valid.min())
    high = float(valid.max())
    span = high - low
    normalized = (
        np.zeros_like(depth) if span <= 0 else np.clip((depth - low) / span, 0.0, 1.0)
    )
    gray = ((1.0 - normalized) * 255.0).astype("uint8")
    gray[~finite] = 0
    gray = (gray >> 3) << 3
    return {
        "kind": "depth",
        "png": encode_png_data_url(gray, max_size),
        "min_m": round(low, 3),
        "max_m": round(high, 3),
    }
