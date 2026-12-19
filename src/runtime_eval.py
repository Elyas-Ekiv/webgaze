"""Measure model size, inference time, and live-URL real-DOM predictions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import IMG_H, IMG_W, MODELS_DIR, RESULTS
from src.data.dataset import load_manifest
from src.infer import load_checkpoint, predict_bgr
from src.metrics.saliency import correlation_coefficient, similarity
from src.models.multimodal import build_model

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

LIVE_URLS = [
    "https://example.com/",
    "https://www.wikipedia.org/",
    "https://en.wikipedia.org/wiki/Web_page",
    "https://news.ycombinator.com/",
    "https://www.python.org/",
    "https://httpbin.org/html",
    "https://www.bbc.com/news",
    "https://github.com/",
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def model_size_table() -> list[dict]:
    rows = []
    for name in ("resnet_only", "mlp_only", "transformer_only", "vit_only", "concat", "attention"):
        path = MODELS_DIR / f"{name}.pth"
        model = build_model(name)
        params = int(sum(item.numel() for item in model.parameters()))
        trainable = int(sum(item.numel() for item in model.parameters() if item.requires_grad))
        rows.append(
            {
                "model": name,
                "parameters": params,
                "trainable_parameters": trainable,
                "checkpoint_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
            }
        )
    best = MODELS_DIR / "best_multimodal_model.pth"
    if best.exists():
        payload = torch.load(best, map_location="cpu", weights_only=False)
        model = build_model(payload["model_name"])
        rows.append(
            {
                "model": "best_multimodal_model",
                "selected": payload["model_name"],
                "parameters": int(sum(item.numel() for item in model.parameters())),
                "checkpoint_mb": round(best.stat().st_size / (1024 * 1024), 2),
            }
        )
    return rows


def _time_calls(fn, device: torch.device, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    array = np.array(samples, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean_ms": float(array.mean()),
        "std_ms": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
    }


def measure_inference(image_bgr: np.ndarray) -> dict:
    results = {}
    for device_name in ("cuda", "cpu"):
        if device_name == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(device_name)
        model, device, name, _note = load_checkpoint(MODELS_DIR / "best_multimodal_model.pth", device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def end_to_end():
            predict_bgr(model, image_bgr, device)

        resized = cv2.resize(image_bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        from src.data.structural import extract_prototype

        features, mask, _regions = extract_prototype(resized)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        image_t = image.to(device)
        struct_t = torch.from_numpy(features).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)

        @torch.no_grad()
        def forward_only():
            model(image_t, struct_t, mask_t)

        results[device_name] = {
            "model": name,
            "end_to_end_screenshot": _time_calls(end_to_end, device, warmup=5, repeats=30),
            "forward_only": _time_calls(forward_only, device, warmup=5, repeats=30),
        }
        if device.type == "cuda":
            results[device_name]["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def capture_url(url: str) -> tuple[np.ndarray, list[dict], float]:
    from playwright.sync_api import sync_playwright

    start = time.perf_counter()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 768})
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(1200)
        png = page.screenshot(full_page=False)
        dom = page.evaluate(DOM_SCRIPT)
        browser.close()
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Screenshot failed")
    height, width = image.shape[:2]
    sx, sy = IMG_W / width, IMG_H / height
    boxes = [
        {
            "x": int(box["x"] * sx),
            "y": int(box["y"] * sy),
            "width": max(1, int(box["width"] * sx)),
            "height": max(1, int(box["height"] * sy)),
            "element_type": box["element_type"],
            "text_length": box["text_length"],
            "font_size": box["font_size"],
            "text": box.get("text") or "",
        }
        for box in dom["boxes"]
    ]
    return image, boxes, (time.perf_counter() - start) * 1000.0


def evaluate_live_urls() -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device, name, _note = load_checkpoint(MODELS_DIR / "best_multimodal_model.pth", device)
    pages = []
    for url in LIVE_URLS:
        row = {"url": url, "ok": False}
        try:
            image, boxes, capture_ms = capture_url(url)
            start = time.perf_counter()
            heatmap_dom, regions_dom = predict_bgr(model, image, device, boxes)
            _sync(device)
            dom_ms = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            heatmap_img, regions_img = predict_bgr(model, image, device, None)
            _sync(device)
            image_ms = (time.perf_counter() - start) * 1000.0
            text_regions = sum(1 for box in boxes if float(box.get("text_length") or 0) > 0)
            font_regions = sum(1 for box in boxes if float(box.get("font_size") or 0) > 0)
            row.update(
                {
                    "ok": True,
                    "capture_ms": round(capture_ms, 1),
                    "real_dom_infer_ms": round(dom_ms, 2),
                    "screenshot_infer_ms": round(image_ms, 2),
                    "real_dom_regions": len(regions_dom),
                    "screenshot_regions": len(regions_img),
                    "boxes_with_text": text_regions,
                    "boxes_with_font": font_regions,
                    "heatmap_cc_dom_vs_screenshot": round(correlation_coefficient(heatmap_dom, heatmap_img), 4),
                    "heatmap_sim_dom_vs_screenshot": round(similarity(heatmap_dom, heatmap_img), 4),
                }
            )
        except Exception as exc:
            row["error"] = str(exc)
        pages.append(row)
        print(url, "ok" if row["ok"] else row.get("error"))

    ok_pages = [row for row in pages if row.get("ok")]
    summary = {
        "model": name,
        "device": str(device),
        "attempted": len(pages),
        "succeeded": len(ok_pages),
        "note": (
            "Live pages have no eye-tracking ground truth, so this evaluation checks that real DOM "
            "capture works and compares real-DOM heatmaps with screenshot-estimated heatmaps."
        ),
    }
    if ok_pages:
        summary.update(
            {
                "mean_capture_ms": float(np.mean([row["capture_ms"] for row in ok_pages])),
                "mean_real_dom_infer_ms": float(np.mean([row["real_dom_infer_ms"] for row in ok_pages])),
                "mean_screenshot_infer_ms": float(np.mean([row["screenshot_infer_ms"] for row in ok_pages])),
                "mean_real_dom_regions": float(np.mean([row["real_dom_regions"] for row in ok_pages])),
                "mean_screenshot_regions": float(np.mean([row["screenshot_regions"] for row in ok_pages])),
                "mean_heatmap_cc_dom_vs_screenshot": float(
                    np.mean([row["heatmap_cc_dom_vs_screenshot"] for row in ok_pages])
                ),
                "mean_heatmap_sim_dom_vs_screenshot": float(
                    np.mean([row["heatmap_sim_dom_vs_screenshot"] for row in ok_pages])
                ),
            }
        )
    return {"summary": summary, "pages": pages}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_manifest()
    fiwi = frame[frame.dataset == "fiwi"]
    image = cv2.imread(str(fiwi.iloc[0]["image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Could not read a FiWi image for timing.")

    runtime = {
        "image": Path(str(fiwi.iloc[0]["image"])).name,
        "input_size": [IMG_W, IMG_H],
        "models": model_size_table(),
        "inference": measure_inference(image),
        "protocol": {
            "warmup": 5,
            "repeats": 30,
            "end_to_end_screenshot": "resize + image-to-DOM features + forward pass",
            "forward_only": "model forward after features are already on device",
        },
    }
    (RESULTS / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print("wrote", RESULTS / "runtime.json")

    url_eval = evaluate_live_urls()
    (RESULTS / "url_eval.json").write_text(json.dumps(url_eval, indent=2), encoding="utf-8")
    print("wrote", RESULTS / "url_eval.json")
    print(json.dumps(url_eval["summary"], indent=2))


if __name__ == "__main__":
    main()
