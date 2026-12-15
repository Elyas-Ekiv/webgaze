"""WebGaze MCP server for Cursor, Claude, and other MCP clients."""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import cv2
import numpy as np
from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

INSTRUCTIONS = (
    "WebGaze predicts where people look on a webpage. "
    "Use webgaze_info for status, webgaze_sample for a random demo page, "
    "webgaze_predict_url to capture a live page, or webgaze_predict_image "
    "for a screenshot (PNG/JPEG base64). Responses are compact by default; "
    "set include_images=true only when you need heatmap/screenshot data URLs."
)


def compact_result(payload: dict[str, Any], include_images: bool = False) -> dict[str, Any]:
    """Shrink prediction payloads so agents are not flooded with base64."""
    explanation = payload.get("explanation") or {}
    story = explanation.get("story") or {}
    out: dict[str, Any] = {
        "model": payload.get("model"),
        "checkpoint_note": payload.get("checkpoint_note"),
        "display": payload.get("display"),
        "source": payload.get("source"),
        "sample_name": payload.get("sample_name"),
        "structure_mode": payload.get("structure_mode"),
        "region_counts": payload.get("region_counts"),
        "hotspots": payload.get("hotspots") or [],
        "regions": payload.get("regions") or [],
        "explanation": {
            "basis": explanation.get("basis"),
            "summary": explanation.get("summary"),
            "story": {
                "page": story.get("page"),
                "look": story.get("look"),
            },
            "changes": explanation.get("changes") or explanation.get("edits") or [],
            "source": explanation.get("source"),
            "model": explanation.get("model"),
            "error": explanation.get("error"),
        },
        "images_included": False,
    }
    if include_images:
        out["images_included"] = True
        for key in ("screenshot", "heatmap", "overlay"):
            if payload.get(key):
                out[key] = payload[key]
    else:
        out["image_keys_available"] = [
            key for key in ("screenshot", "heatmap", "overlay") if payload.get(key)
        ]
    return out


def _decode_image_b64(image_base64: str) -> np.ndarray:
    raw = (image_base64 or "").strip()
    if not raw:
        raise ValueError("image_base64 is empty")
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        buf = base64.b64decode(raw, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("image_base64 is not valid base64") from exc
    image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes as PNG or JPEG")
    return image


def build_mcp() -> FastMCP:
    token = os.environ.get("MCP_API_TOKEN", "").strip()
    auth = None
    if token:
        auth = StaticTokenVerifier(
            tokens={token: {"client_id": "webgaze-mcp", "scopes": ["webgaze"]}},
            required_scopes=["webgaze"],
        )

    mcp = FastMCP(
        name="WebGaze",
        instructions=INSTRUCTIONS,
        version="1.0.0",
        website_url=os.environ.get("WEBGAZE_PUBLIC_URL", "").strip() or None,
        auth=auth,
    )

    @mcp.tool
    async def webgaze_info() -> dict[str, Any]:
        """Return WebGaze status, reported FiWi metrics, and checkpoint notes."""
        from app import main as wg

        return wg.info()

    @mcp.tool
    async def webgaze_sample(include_images: bool = False) -> dict[str, Any]:
        """Run attention prediction on a random bundled sample webpage screenshot."""
        from app import main as wg

        paths = wg._sample_paths()
        if not paths:
            return {"error": "No sample images are available on this server."}
        import random

        path = random.choice(paths)
        async with wg._predict_slot():
            payload = wg._predict(cv2.imread(str(path), cv2.IMREAD_COLOR), source="sample")
        payload["sample_name"] = path.stem
        return compact_result(payload, include_images=include_images)

    @mcp.tool
    async def webgaze_predict_url(url: str, include_images: bool = False) -> dict[str, Any]:
        """Capture a public http(s) webpage and predict where people look."""
        from app import main as wg
        from fastapi import HTTPException

        try:
            async with wg._predict_slot():
                payload = await wg._from_url(url)
        except HTTPException as exc:
            return {"error": str(exc.detail), "status_code": exc.status_code}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}
        return compact_result(payload, include_images=include_images)

    @mcp.tool
    async def webgaze_predict_image(
        image_base64: str,
        include_images: bool = False,
    ) -> dict[str, Any]:
        """Predict attention on a PNG/JPEG screenshot provided as base64 (data URLs ok)."""
        from app import main as wg
        from fastapi import HTTPException

        try:
            image = _decode_image_b64(image_base64)
            from src.data.website_gate import assert_website_screenshot

            assert_website_screenshot(image)
            async with wg._predict_slot():
                payload = wg._predict(image, source="upload")
        except HTTPException as exc:
            return {"error": str(exc.detail), "status_code": exc.status_code}
        except ValueError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}
        return compact_result(payload, include_images=include_images)

    @mcp.tool
    async def webgaze_connection_help() -> dict[str, Any]:
        """Return MCP endpoint paths and example client config snippets."""
        token_required = bool(os.environ.get("MCP_API_TOKEN", "").strip())
        public = os.environ.get("WEBGAZE_PUBLIC_URL", "").strip().rstrip("/")
        base = public or "https://YOUR-WEBGAZE-HOST"
        endpoint = f"{base}/mcp/"
        headers = {"Authorization": "Bearer YOUR_MCP_API_TOKEN"} if token_required else {}
        cursor = {
            "mcpServers": {
                "webgaze": {
                    "url": endpoint,
                    **({"headers": headers} if headers else {}),
                }
            }
        }
        claude_desktop = {
            "mcpServers": {
                "webgaze": {
                    "type": "url",
                    "url": endpoint,
                    **({"headers": headers} if headers else {}),
                }
            }
        }
        vscode = {
            "servers": {
                "webgaze": {
                    "url": endpoint,
                    **({"headers": headers} if headers else {}),
                }
            }
        }
        return {
            "endpoint": endpoint,
            "transport": "streamable-http",
            "token_required": token_required,
            "tools": [
                "webgaze_info",
                "webgaze_sample",
                "webgaze_predict_url",
                "webgaze_predict_image",
                "webgaze_connection_help",
            ],
            "configs": {
                "cursor": cursor,
                "claude_desktop": claude_desktop,
                "vscode": vscode,
            },
            "notes": [
                "Use the trailing slash on /mcp/.",
                "Prefer include_images=false unless you need the heatmap data URLs.",
                "URL capture blocks private and metadata hosts.",
            ],
        }

    @mcp.resource("webgaze://status")
    async def status_resource() -> str:
        """JSON status snapshot for MCP clients that prefer resources."""
        from app import main as wg

        return json.dumps(wg.info(), indent=2)

    return mcp
