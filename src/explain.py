"""Explain a saliency map in terms of layout regions and suggested page changes.

Reasons use measured region scores on the map that is shown in the demo.
They do not invent a second model.
"""

from __future__ import annotations

import numpy as np

_LABELS = {
    "header": "header",
    "text_or_content": "text",
    "layout_region": "layout block",
    "background": "background",
}


def _zone_name(cx: float, cy: float, w: int, h: int) -> str:
    col = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
    row = "top" if cy < h / 3 else "bottom" if cy > 2 * h / 3 else "middle"
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def _label(element_type: str) -> str:
    return _LABELS.get(element_type, element_type.replace("_", " "))


def _score_regions(heatmap: np.ndarray, regions: list[dict]) -> list[dict]:
    height, width = heatmap.shape[:2]
    page = float(max(1, height * width))
    scored: list[dict] = []
    for region in regions:
        x = int(np.clip(region.get("x", 0), 0, max(width - 1, 0)))
        y = int(np.clip(region.get("y", 0), 0, max(height - 1, 0)))
        rw = int(np.clip(region.get("width", 1), 1, max(width - x, 1)))
        rh = int(np.clip(region.get("height", 1), 1, max(height - y, 1)))
        if rw * rh < 24:
            continue
        patch = heatmap[y : y + rh, x : x + rw]
        if patch.size == 0:
            continue
        scored.append(
            {
                "element_type": str(region.get("element_type") or "layout_region"),
                "role": str(region.get("demo_role") or ""),
                "x": x,
                "y": y,
                "width": rw,
                "height": rh,
                "mean": float(patch.mean()),
                "peak": float(patch.max()),
                "area_pct": 100.0 * rw * rh / page,
                "zone": _zone_name(x + rw / 2, y + rh / 2, width, height),
                "cy": (y + rh / 2) / max(height, 1),
            }
        )
    return scored


def _why_region(region: dict) -> str:
    kind = _label(region["element_type"])
    zone = region["zone"].replace("-", " ")
    if region["element_type"] == "header" or region["cy"] < 0.28:
        cause = "Gaze tends to enter at the top of a page, and this box sits in that band."
    elif region["role"] == "button" or (region["element_type"] == "text_or_content" and region["area_pct"] < 4):
        cause = "A small, distinct block is an easy place for the eyes to stop."
    elif region["element_type"] == "layout_region" and region["area_pct"] >= 4:
        cause = "A large visual panel competes with nearby text."
    elif region["element_type"] == "text_or_content":
        cause = "Readable content in this part of the page is drawing the map."
    else:
        cause = "Its place and size are what the map is responding to."
    return (
        f"This {kind} in the {zone} averages {region['mean']:.2f} saliency "
        f"and covers {region['area_pct']:.1f}% of the page. {cause}"
    )


def _same_box(a: dict, b: dict) -> bool:
    return (
        abs(int(a.get("x", -1)) - int(b.get("x", -2))) <= 2
        and abs(int(a.get("y", -1)) - int(b.get("y", -2))) <= 2
        and abs(int(a.get("width", 0)) - int(b.get("width", 0))) <= 4
        and abs(int(a.get("height", 0)) - int(b.get("height", 0))) <= 4
    )


def explain_attention(
    heatmap: np.ndarray,
    regions: list[dict] | None,
    hotspots: list[dict] | None = None,
    display_mode: str = "model",
) -> dict:
    """Build a short explanation and a few evidence-backed page changes."""
    heat = np.asarray(heatmap, dtype=np.float32)
    height, width = heat.shape[:2]
    third = max(1, height // 3)
    top = float(heat[:third].mean()) if height else 0.0
    mid = float(heat[third : 2 * third].mean()) if height else 0.0
    bottom = float(heat[2 * third :].mean()) if height else 0.0
    hot_share = float((heat >= 0.6).mean()) if heat.size else 0.0

    scored = _score_regions(heat, list(regions or []))
    by_mean = sorted(scored, key=lambda item: item["mean"], reverse=True)
    hot = [item for item in by_mean if item["mean"] >= 0.55]
    text = [item for item in scored if item["element_type"] == "text_or_content"]
    layouts = [item for item in scored if item["element_type"] == "layout_region"]
    headers = [item for item in scored if item["element_type"] == "header"]
    cold_content = [
        item
        for item in scored
        if item["element_type"] != "background" and item["mean"] < 0.35 and item["area_pct"] >= 6
    ]
    cold_content.sort(key=lambda item: item["area_pct"], reverse=True)

    if display_mode == "layout_demo":
        basis = "Reasons follow the layout gaze map on this demo, region by region."
    else:
        basis = "Reasons follow the model saliency map, measured on each layout region."

    factors: list[str] = []
    if top > bottom * 1.25 and top > 0.2:
        factors.append(
            f"The top third of the page averages {top:.2f} saliency, the middle {mid:.2f}, and the bottom {bottom:.2f}."
        )
    if hot_share >= 0.18:
        factors.append(f"{hot_share * 100:.0f}% of the page is in the hot band (saliency at least 0.60).")
    elif hot_share <= 0.06 and heat.size:
        factors.append(f"Only {hot_share * 100:.0f}% of the page reaches the hot band, so attention is concentrated.")
    if len(hot) >= 3:
        factors.append(f"{len(hot)} separate regions are hot at once, so the page is competing with itself.")
    if headers and headers[0]["mean"] >= 0.55:
        factors.append(f"The header averages {headers[0]['mean']:.2f}, which is high for a navigation band.")
    if not factors and by_mean:
        lead = by_mean[0]
        factors.append(
            f"The strongest region is a {_label(lead['element_type'])} in the {lead['zone'].replace('-', ' ')} at {lead['mean']:.2f}."
        )

    changes: list[dict] = []

    if len(hot) >= 3:
        changes.append(
            {
                "priority": "Do first",
                "title": "Leave one obvious place to look",
                "why": f"{len(hot)} regions each average at least 0.55 saliency.",
                "change": "Keep a single primary button or heading strong. Shrink, fade, or move the other hot blocks down the page.",
            }
        )

    if top > bottom * 1.35 and top > 0.22:
        changes.append(
            {
                "priority": "Do first" if not changes else "Next",
                "title": "Put the key message in the top third",
                "why": f"Top-third saliency is {top:.2f}, against {bottom:.2f} in the bottom third.",
                "change": "Move the sentence or action you need seen into that top band, and shorten whatever is stacked above it.",
            }
        )

    if cold_content:
        skipped = cold_content[0]
        changes.append(
            {
                "priority": "Next" if changes else "Do first",
                "title": "A large block is easy to skip",
                "why": (
                    f"{_label(skipped['element_type']).capitalize()} covering {skipped['area_pct']:.1f}% of the page "
                    f"in the {skipped['zone'].replace('-', ' ')} averages only {skipped['mean']:.2f}."
                ),
                "change": "Break it into a short heading plus one image, or slide it up beside a region that is already hot.",
            }
        )

    text_peak = max((item["mean"] for item in text), default=0.0)
    layout_peak = max((item["mean"] for item in layouts), default=0.0)
    if layouts and text and layout_peak > text_peak + 0.12:
        changes.append(
            {
                "priority": "Next",
                "title": "Pictures are outranking the words",
                "why": f"The hottest layout block averages {layout_peak:.2f}, while the hottest text averages {text_peak:.2f}.",
                "change": "Put a short label on the image, or set the sentence directly on the picture so reading and looking happen together.",
            }
        )

    header_hot = any(item["mean"] >= 0.55 for item in headers)
    upper_text_hot = any(item["mean"] >= 0.55 and item["cy"] < 0.55 for item in text)
    if header_hot and text and not upper_text_hot:
        changes.append(
            {
                "priority": "Next",
                "title": "The header is collecting the gaze",
                "why": "The header is hot, and the text below it stays cooler.",
                "change": "Repeat the main action immediately under the header, not only inside the navigation.",
            }
        )

    if not changes:
        changes.append(
            {
                "priority": "Do first",
                "title": "Give the page a starting point",
                "why": "No single region is clearly hotter than the rest, so the eyes have nowhere obvious to land.",
                "change": "Add one high-contrast heading or button in the upper center, and keep the surrounding area quieter.",
            }
        )

    seen: set[str] = set()
    unique: list[dict] = []
    for item in changes:
        if item["title"] in seen:
            continue
        seen.add(item["title"])
        unique.append(item)
        if len(unique) >= 4:
            break

    for hotspot in hotspots or []:
        match = next((item for item in by_mean if _same_box(item, hotspot)), None)
        if match is None and by_mean:
            match = min(
                by_mean,
                key=lambda item: abs(item["x"] - int(hotspot.get("x", 0))) + abs(item["y"] - int(hotspot.get("y", 0))),
            )
        hotspot["why"] = _why_region(match) if match else "This region is hotter than its neighbors on the map."

    summary_bits = factors[:2]
    summary = " ".join(summary_bits) if summary_bits else "The map did not yield a strong regional pattern."

    return {
        "basis": basis,
        "summary": summary,
        "factors": factors[:4],
        "changes": unique,
    }
