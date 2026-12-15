"""Heuristics to accept webpage screenshots and reject unrelated photos."""

from __future__ import annotations

import cv2
import numpy as np

from src.data.html_dom import image_to_dom


def _edge_structure_score(gray: np.ndarray) -> dict[str, float]:
    edges = cv2.Canny(gray, 80, 160)
    horiz = float(np.mean(edges, axis=1).std())
    vert = float(np.mean(edges, axis=0).std())
    density = float(edges.mean()) / 255.0
    return {
        "horizontal_structure": horiz,
        "vertical_structure": vert,
        "edge_density": density,
        "structure": horiz + vert,
    }


def _color_spread(image_bgr: np.ndarray) -> float:
    small = cv2.resize(image_bgr, (128, 72), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(np.std(hsv[:, :, 1]) + np.std(hsv[:, :, 2]))


def is_website_screenshot(image_bgr: np.ndarray) -> tuple[bool, str, dict]:
    """Return (ok, reason, diagnostics) for an uploaded image."""
    if image_bgr is None or image_bgr.size == 0:
        return False, "That file is not a readable image.", {}

    height, width = image_bgr.shape[:2]
    diagnostics: dict = {"width": int(width), "height": int(height)}
    if min(height, width) < 160:
        return False, "Screenshot is too small. Upload a clear webpage screenshot.", diagnostics
    if max(height, width) > 8000:
        return False, "Image is too large. Upload a normal webpage screenshot.", diagnostics

    aspect = width / float(height)
    diagnostics["aspect"] = round(aspect, 3)
    if aspect < 0.55 or aspect > 3.2:
        return False, "That aspect ratio does not look like a webpage screenshot.", diagnostics

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = _edge_structure_score(gray)
    diagnostics.update({key: round(value, 4) for key, value in edges.items()})
    if edges["edge_density"] < 0.012:
        return False, "Image looks too smooth for a webpage UI. Upload a website screenshot.", diagnostics
    if edges["structure"] < 8.0:
        return False, "No clear page layout detected. Upload a website screenshot, not a photo.", diagnostics

    color_spread = _color_spread(image_bgr)
    diagnostics["color_spread"] = round(color_spread, 3)
    if color_spread > 95 and edges["structure"] < 14:
        return False, "Image looks like a photograph. Only webpage screenshots are accepted.", diagnostics

    _features, _mask, regions, _html = image_to_dom(image_bgr)
    region_count = len(regions or [])
    diagnostics["region_count"] = int(region_count)
    if region_count < 3:
        return False, "Could not find webpage layout regions. Upload a clearer website screenshot.", diagnostics
    if region_count < 5 and edges["structure"] < 16:
        return False, "Layout signal is too weak for a webpage UI. Upload a website screenshot.", diagnostics

    return True, "ok", diagnostics


def assert_website_screenshot(image_bgr: np.ndarray) -> dict:
    """Raise ValueError when the image is not accepted as a webpage screenshot."""
    ok, reason, diagnostics = is_website_screenshot(image_bgr)
    if not ok:
        raise ValueError(reason)
    return diagnostics
