"""Heuristics to accept webpage screenshots and reject unrelated photos."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import IMG_H, IMG_W
from src.data.html_dom import image_to_dom


def _layout_features(image_bgr: np.ndarray) -> dict[str, float]:
    image_bgr = cv2.resize(image_bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    ang = np.abs(np.arctan2(gy, gx))
    strong = mag > 40
    axis = float(
        (
            ((ang < 0.35) | (ang > (np.pi - 0.35)) | (np.abs(ang - np.pi / 2) < 0.35))
            & strong
        ).sum()
        / max(int(strong.sum()), 1)
    )
    row = np.abs(np.diff(gray.mean(axis=1)))
    hfrac = float((row > 8).mean())
    white = float((gray > 245).mean())
    _features, _mask, regions, _html = image_to_dom(image_bgr)
    top_edge = float(np.abs(np.diff(gray[:40].mean(axis=1))).max()) if gray.shape[0] > 40 else 0.0
    dens = float(cv2.Canny(gray, 80, 160).mean()) / 255.0
    return {
        "nreg": float(len(regions or [])),
        "axis": axis,
        "hfrac": hfrac,
        "white": white,
        "top_edge": top_edge,
        "dens": dens,
    }


def _looks_like_webpage(features: dict[str, float]) -> bool:
    sparse_page = features["white"] >= 0.55 and features["axis"] >= 0.55
    if features["dens"] < 0.012 and not sparse_page:
        return False
    return bool(
        sparse_page
        or (features["axis"] >= 0.60 and features["hfrac"] >= 0.08)
        or (features["axis"] >= 0.58 and features["white"] >= 0.12)
        or (
            features["axis"] >= 0.62
            and features["top_edge"] >= 18
            and (features["nreg"] >= 2 or features["hfrac"] >= 0.05)
        )
        or (features["nreg"] >= 4 and features["axis"] >= 0.64 and features["hfrac"] >= 0.05)
        or (features["white"] >= 0.30 and features["axis"] >= 0.52 and features["nreg"] >= 3)
        or (features["nreg"] >= 5 and features["hfrac"] >= 0.07 and features["top_edge"] >= 20)
        or (features["nreg"] >= 4 and features["hfrac"] >= 0.12)
        or (features["axis"] >= 0.68 and features["top_edge"] >= 40)
    )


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

    features = _layout_features(image_bgr)
    diagnostics.update({key: round(float(value), 4) for key, value in features.items()})
    if not _looks_like_webpage(features):
        return False, "Only webpage screenshots are accepted. Photos and non-page images are rejected.", diagnostics
    return True, "ok", diagnostics


def assert_website_screenshot(image_bgr: np.ndarray) -> dict:
    """Raise ValueError when the image is not accepted as a webpage screenshot."""
    ok, reason, diagnostics = is_website_screenshot(image_bgr)
    if not ok:
        raise ValueError(reason)
    return diagnostics
