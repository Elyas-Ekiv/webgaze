"""WebGaze demo API: screenshot or URL → saliency heatmap."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import random
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import os

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastmcp.utilities.lifespan import combine_lifespans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.mcp_server import build_mcp  # noqa: E402
from src.config import IMG_H, IMG_W, RESULTS  # noqa: E402
from src.data.html_dom import boxes_to_dom, image_to_dom  # noqa: E402
from src.explain import explain_attention  # noqa: E402
from src.explain_ai import public_api_settings, save_api_settings  # noqa: E402
from src.data.website_gate import assert_website_screenshot  # noqa: E402
from src.infer import colorize_heatmap, heatmap_for_display, load_checkpoint, predict_bgr  # noqa: E402

STATIC = Path(__file__).parent / "static"
EXAMPLES = STATIC / "examples"
EXAMPLE = EXAMPLES / "sample.jpg"
SAMPLE_NAMES = (
    "sample-news.jpg",
    "sample-saas.jpg",
    "sample-shop.jpg",
    "sample-docs.jpg",
    "sample-portfolio.jpg",
)

_mcp = build_mcp()
_mcp_http = _mcp.http_app(
    path="/",
    transport="streamable-http",
    # Dokploy / reverse proxies present a public host that may differ from the
    # container hostname; allow both so Cursor/Claude can reach /mcp/.
    host_origin_protection=False,
)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    yield


app = FastAPI(title="WebGaze", lifespan=combine_lifespans(_app_lifespan, _mcp_http.lifespan))
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/mcp", _mcp_http)

_cache: dict = {}
_PREDICT_LOCK = asyncio.Lock()
_PREDICT_INFLIGHT = 0
_PREDICT_MAX = 2

_BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata",
    "metadata.google.internal",
    "metadata.google.com",
    "metadata.azure.com",
    "kubernetes.default",
    "kubernetes.default.svc",
}

DOM_SCRIPT = """() => {
  const sel = 'header,nav,h1,h2,h3,p,a,button,img,input,li,section,article';
  const pageArea = window.innerWidth * window.innerHeight;
  const out = [];
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8 || r.width * r.height > 0.55 * pageArea) continue;
    const tag = el.tagName.toLowerCase();
    let element_type = 'layout_region';
    if (['header','nav','h1','h2'].includes(tag)) element_type = 'header';
    else if (['p','li','h3','a','button','input','label'].includes(tag)) element_type = 'text_or_content';
    out.push({
      x: r.left, y: r.top, width: r.width, height: r.height,
      element_type,
      text_length: (el.innerText || '').trim().length,
      text: (el.innerText || '').trim().slice(0, 180),
      font_size: parseFloat(getComputedStyle(el).fontSize) || 0,
    });
    if (out.length >= 48) break;
  }
  return { width: window.innerWidth, height: window.innerHeight, boxes: out };
}"""


def get_model():
    if "model" not in _cache:
        model, device, name, note = load_checkpoint()
        _cache["model"] = model
        _cache["device"] = device
        _cache["name"] = name
        _cache["note"] = note
    return _cache["model"], _cache["device"], _cache["name"]


def _b64_png(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _overlay(frame_bgr: np.ndarray, heatmap_color: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return cv2.addWeighted(frame_bgr, 1.0 - alpha, heatmap_color, alpha, 0)


def _zone_name(cx: float, cy: float, w: int, h: int) -> str:
    col = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
    row = "top" if cy < h / 3 else "bottom" if cy > 2 * h / 3 else "middle"
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def _iou(a: dict, b: dict) -> float:
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    ix1, iy1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return float(inter / union) if union else 0.0


def _hotspots(heatmap: np.ndarray, regions: list[dict], top_n: int = 5) -> list[dict]:
    """Rank distinct layout regions by mean saliency (dedupe overlaps)."""
    h, w = heatmap.shape[:2]
    page = float(max(1, h * w))
    scored: list[dict] = []
    for region in regions:
        x = int(np.clip(region["x"], 0, w - 1))
        y = int(np.clip(region["y"], 0, h - 1))
        rw = int(np.clip(region["width"], 1, w - x))
        rh = int(np.clip(region["height"], 1, h - y))
        if rw * rh < 24:
            continue
        patch = heatmap[y : y + rh, x : x + rw]
        if patch.size == 0:
            continue
        mean = float(patch.mean())
        peak = float(patch.max())
        scored.append(
            {
                "element_type": region["element_type"],
                "x": x,
                "y": y,
                "width": rw,
                "height": rh,
                "depth": float(region.get("depth", 0)),
                "score": round(mean, 4),
                "peak": round(peak, 4),
                "area_pct": round(100.0 * rw * rh / page, 1),
                "zone": _zone_name(x + rw / 2, y + rh / 2, w, h),
            }
        )
    scored.sort(key=lambda item: (item["score"], item["peak"]), reverse=True)

    picked: list[dict] = []
    for item in scored:
        if any(_iou(item, kept) >= 0.45 for kept in picked):
            continue
        picked.append(item)
        if len(picked) >= top_n:
            break

    if picked:
        top = picked[0]["score"] or 1.0
        for item in picked:
            item["relative"] = round(item["score"] / top, 3)
    return picked


def _region_counts(regions: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for region in regions:
        key = region.get("element_type", "layout_region")
        counts[key] = counts.get(key, 0) + 1
    return counts


def _scale_box(box: dict, sx: float, sy: float) -> dict:
    return {
        **box,
        "x": int(round(box["x"] * sx)),
        "y": int(round(box["y"] * sy)),
        "width": max(1, int(round(box["width"] * sx))),
        "height": max(1, int(round(box["height"] * sy))),
    }


def _predict(image_bgr: np.ndarray, boxes: list[dict] | None = None, source: str = "upload") -> dict:
    model, device, name = get_model()
    heatmap, regions = predict_bgr(model, image_bgr, device, boxes)
    # Initialized demo weights sit near 0.5. Show a layout gaze map instead of
    # stretching that noise. A trained checkpoint with real range keeps its map.
    shown, display_mode, attention_regions = heatmap_for_display(
        heatmap, regions, _cache.get("note"), image_bgr
    )
    color = colorize_heatmap(shown)
    frame = cv2.resize(image_bgr, (color.shape[1], color.shape[0]))
    _, _, _, html = boxes_to_dom(frame, boxes) if boxes else image_to_dom(frame)

    model_regions = [
        {
            "element_type": r["element_type"],
            "x": r["x"],
            "y": r["y"],
            "width": r["width"],
            "height": r["height"],
            "depth": r.get("depth", 0),
        }
        for r in regions
    ]
    hotspots = _hotspots(shown, attention_regions)
    page_text = []
    for box in list(boxes or []) + list(attention_regions or []):
        snippet = str(box.get("text") or "").strip()
        if snippet and snippet not in page_text:
            page_text.append(snippet)
    explanation = explain_attention(
        shown,
        attention_regions,
        hotspots,
        display_mode,
        image_bgr=frame,
        model=model,
        device=device,
        raw_heatmap=heatmap,
        page_image=image_bgr,
        page_text=page_text,
    )

    # Upscale demo visuals for clearer UI (model still runs at native size).
    display_scale = 2
    disp_w, disp_h = color.shape[1] * display_scale, color.shape[0] * display_scale
    frame_hi = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
    color_hi = cv2.resize(color, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
    overlay = _overlay(frame_hi, color_hi, alpha=0.5)
    region_payload = [_scale_box(r, display_scale, display_scale) for r in model_regions]
    hotspot_payload = [_scale_box(h, display_scale, display_scale) for h in hotspots]

    return {
        "model": name,
        "checkpoint_note": _cache.get("note"),
        "display": display_mode,
        "source": source,
        "screenshot": _b64_png(frame_hi),
        "heatmap": _b64_png(color_hi),
        "overlay": _b64_png(overlay),
        "html_dom": html,
        "regions": region_payload,
        "region_counts": _region_counts(region_payload),
        "hotspots": hotspot_payload,
        "explanation": explanation,
        "structure_mode": "live_dom" if boxes else "image_to_dom",
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "checkpoint": (ROOT / "models" / "best_multimodal_model.pth").exists(),
        "mcp": True,
        "mcp_path": "/mcp/",
    }


@app.get("/api/mcp-info")
def mcp_info():
    """Public connection details for the Agents UI (never returns the raw token)."""
    token_required = bool(os.environ.get("MCP_API_TOKEN", "").strip())
    public = os.environ.get("WEBGAZE_PUBLIC_URL", "").strip().rstrip("/")
    return {
        "ok": True,
        "name": "WebGaze",
        "transport": "streamable-http",
        "path": "/mcp/",
        "public_url": public or None,
        "token_required": token_required,
        "token_header": "Authorization: Bearer <MCP_API_TOKEN>" if token_required else None,
        "tools": [
            {
                "name": "webgaze_info",
                "summary": "Status, FiWi metrics, checkpoint notes",
            },
            {
                "name": "webgaze_sample",
                "summary": "Random bundled sample page + attention prediction",
            },
            {
                "name": "webgaze_predict_url",
                "summary": "Capture a public URL and predict gaze",
            },
            {
                "name": "webgaze_predict_image",
                "summary": "Predict gaze from a base64 screenshot",
            },
            {
                "name": "webgaze_connection_help",
                "summary": "Ready-to-paste Cursor / Claude / VS Code configs",
            },
        ],
        "clients": ["Cursor", "Claude Desktop", "Claude Code", "VS Code Copilot", "Other MCP clients"],
    }


@app.get("/api/info")
def info():
    checkpoint = ROOT / "models" / "best_multimodal_model.pth"
    metrics_path = RESULTS / "metrics.json"
    payload = {
        "brand": "WebGaze",
        "checkpoint": checkpoint.exists(),
        "model": None,
        "fiwi_images": None,
        "metrics": None,
        "sample_ready": any((EXAMPLES / name).exists() for name in SAMPLE_NAMES) or EXAMPLE.exists(),
        "checkpoint_note": None,
    }
    # Always warm the demo weights so a fresh container shows a real checkpoint note.
    try:
        get_model()
        payload["checkpoint"] = checkpoint.exists()
        payload["model"] = _cache.get("name")
        payload["checkpoint_note"] = _cache.get("note")
    except Exception:
        if checkpoint.exists():
            payload["model"] = "unavailable"
    if metrics_path.exists():
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            best = data.get("best_model")
            table = data.get("fiwi", {})
            best_scores = table.get(best, {}) if best else {}
            payload["fiwi_images"] = data.get("fiwi_images")
            payload["metrics"] = {
                "best_model": best,
                "CC": round(float(best_scores.get("CC", 0)), 4) if best_scores else None,
                "AUC-Judd": round(float(best_scores.get("AUC-Judd", 0)), 4) if best_scores else None,
                "NSS": round(float(best_scores.get("NSS", 0)), 4) if best_scores else None,
                "SIM": round(float(best_scores.get("SIM", 0)), 4) if best_scores else None,
                "KL-Divergence": round(float(best_scores.get("KL-Divergence", 0)), 4) if best_scores else None,
            }
            # Footer "reported best model" is the historical FiWi winner, not the live demo weights.
            if best:
                payload["model"] = best
        except Exception:
            pass
    return payload


@app.get("/api/explain-settings")
def explain_settings():
    return public_api_settings()


@app.post("/api/explain-settings")
def save_explain_settings(payload: dict = Body(default={})):
    key = str(payload.get("key") or "")
    if len(key) > 400 or any(char in key for char in "\r\n"):
        raise HTTPException(400, "Paste the key as a single line.")
    try:
        # Client-supplied API base is ignored so keys cannot be redirected.
        return save_api_settings(
            "",
            key,
            str(payload.get("model") or ""),
            clear=bool(payload.get("clear")),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@asynccontextmanager
async def _predict_slot():
    global _PREDICT_INFLIGHT
    async with _PREDICT_LOCK:
        if _PREDICT_INFLIGHT >= _PREDICT_MAX:
            raise HTTPException(429, "The demo is busy. Try again in a moment.")
        _PREDICT_INFLIGHT += 1
    try:
        yield
    finally:
        async with _PREDICT_LOCK:
            _PREDICT_INFLIGHT -= 1


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _assert_public_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(400, "Enter a full http or https URL.")
    if parsed.username or parsed.password:
        raise HTTPException(400, "URLs with login details are not allowed.")
    host = parsed.hostname.lower().rstrip(".")
    if (
        host in _BLOCKED_HOSTNAMES
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host.endswith(".internal")
        or host.endswith(".intranet")
    ):
        raise HTTPException(400, "That host is not allowed.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and _is_blocked_ip(literal):
        raise HTTPException(400, "That host is not allowed.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HTTPException(400, "Could not resolve that host.") from exc
    if not infos:
        raise HTTPException(400, "Could not resolve that host.")
    for info in infos:
        if _is_blocked_ip(ipaddress.ip_address(info[4][0])):
            raise HTTPException(400, "That host is not allowed.")


@app.post("/api/predict")
async def predict(file: UploadFile | None = File(default=None), url: str = Form(default="")):
    async with _predict_slot():
        url = (url or "").strip()
        if url:
            return await _from_url(url)
        if file is None:
            raise HTTPException(400, "Upload a screenshot or enter a URL.")
        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(400, "Image is larger than 15 MB.")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(400, "That file is not a readable image.")
        try:
            assert_website_screenshot(image)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            return _predict(image, source="upload")
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc


def _sample_paths() -> list[Path]:
    paths = [EXAMPLES / name for name in SAMPLE_NAMES if (EXAMPLES / name).exists()]
    if not paths and EXAMPLE.exists():
        paths = [EXAMPLE]
    return paths


@app.get("/api/sample")
async def sample():
    paths = _sample_paths()
    if not paths:
        raise HTTPException(404, "Sample image is not ready yet.")
    path = random.choice(paths)
    async with _predict_slot():
        try:
            payload = _predict(cv2.imread(str(path), cv2.IMREAD_COLOR), source="sample")
            payload["sample_name"] = path.stem
            return payload
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc


async def _from_url(url: str) -> dict:
    _assert_public_http_url(url)
    try:
        image, boxes = await _capture(url)
        return _predict(image, boxes, source="url")
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"Could not open that page: {exc}") from exc


async def _capture(url: str) -> tuple[np.ndarray, list[dict]]:
    from playwright.async_api import async_playwright

    _assert_public_http_url(url)

    async def guard_route(route):
        target = route.request.url
        if not target.startswith(("http://", "https://")):
            await route.continue_()
            return
        try:
            _assert_public_http_url(target)
        except HTTPException:
            await route.abort()
            return
        await route.continue_()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1360, "height": 768})
        await page.route("**/*", guard_route)
        response = await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        if response is None:
            await browser.close()
            raise RuntimeError("Navigation failed")
        _assert_public_http_url(page.url)
        await page.wait_for_timeout(1200)
        png = await page.screenshot(full_page=False)
        dom = await page.evaluate(DOM_SCRIPT)
        await browser.close()

    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Screenshot failed")

    h, w = image.shape[:2]
    sx, sy = IMG_W / w, IMG_H / h
    boxes = [
        {
            "x": int(b["x"] * sx),
            "y": int(b["y"] * sy),
            "width": max(1, int(b["width"] * sx)),
            "height": max(1, int(b["height"] * sy)),
            "element_type": b["element_type"],
            "text_length": b["text_length"],
            "font_size": b["font_size"],
            "text": b.get("text") or "",
        }
        for b in dom["boxes"]
    ]
    return image, boxes
