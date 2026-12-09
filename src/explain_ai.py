"""Turn measured saliency facts into page edits with an instruction model.

Uses an OpenAI-compatible chat API when EXPLAIN_API_BASE is set.
Otherwise it runs Qwen2.5-1.5B-Instruct locally so the demo still answers.
The model only sees the numbers already measured. If it fails, the caller
keeps the rule-based edits.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

_LOCK = threading.Lock()
_LOCAL = None
_DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-3B-Instruct"
_DEFAULT_API_BASE = "https://api.openai.com/v1"
_DEFAULT_API_MODEL = "gpt-4o-mini"
_SETTINGS = Path(__file__).resolve().parents[1] / "data" / "explain_api.json"

_SYSTEM = (
    "You explain a webpage to the person who can edit it. "
    "You can see the screenshot and a study of where attention goes. "
    "Write in plain sentences. Name the headings, buttons, pictures, and offers you can see. "
    "Do not use the words saliency, heatmap, drop, mean, or band. "
    "Reply with JSON only, no markdown. "
    '{"page": string, "look": string, "edits": [{"title": string, "detail": string}]}. '
    "page says what the screenshot is, in 2 to 4 sentences. "
    "look says where a visitor looks first, what they notice next, and what they skip, in 2 to 4 sentences. "
    "Write exactly 3 edits. Each title is a short action. "
    "Each detail says what to change and why a visitor would then see the important part. "
    "Use the study as evidence. Mention a number only when it makes the sentence clearer."
)


def _facts_text(facts: dict) -> str:
    lines = list(facts.get("lines") or [])
    return "\n".join(str(line) for line in lines if str(line).strip())


def _strip_json(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0]
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return raw[start : end + 1]
    return raw


def _why_uses_measurement(why: str, facts: str) -> bool:
    allowed = set(re.findall(r"\d+(?:\.\d+)?", facts)) | {"1", "2"}
    used = set(re.findall(r"\d+(?:\.\d+)?", why))
    decimals = [number for number in used if "." in number]
    return len(why) >= 40 and bool(decimals) and used <= allowed


def _clean_changes(payload: dict, facts: str) -> dict | None:
    summary = str(payload.get("summary") or "").strip()
    changes = payload.get("changes")
    if not summary or not isinstance(changes, list):
        return None
    cleaned = []
    for item in changes:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        why = str(item.get("why") or "").strip()
        change = str(item.get("change") or "See the measured edit.").strip()
        if not title or not why or not _why_uses_measurement(why, facts):
            continue
        priority = str(item.get("priority") or "Next").strip()
        if priority.lower().startswith("do"):
            priority = "Do first"
        else:
            priority = "Next"
        cleaned.append(
            {
                "priority": priority,
                "title": title[:120],
                "why": why[:320],
                "change": change[:320],
            }
        )
        if len(cleaned) >= 2:
            break
    if not cleaned:
        return None
    cleaned[0]["priority"] = "Do first"
    return {"summary": summary[:400], "changes": cleaned}


def _read_saved() -> dict:
    if not _SETTINGS.exists():
        return {}
    try:
        data = json.loads(_SETTINGS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _locked_api_base() -> str:
    """Only the server environment (or OpenAI default) may choose the API host."""
    return (os.environ.get("EXPLAIN_API_BASE", "").strip() or _DEFAULT_API_BASE).rstrip("/")


def resolve_api() -> dict | None:
    """OpenAI-compatible settings. Environment key wins over the dashboard file."""
    saved = _read_saved()
    env_key = os.environ.get("EXPLAIN_API_KEY", "").strip()
    key = env_key or str(saved.get("key") or "").strip()
    if not key:
        return None
    base = _locked_api_base()
    if env_key and os.environ.get("EXPLAIN_MODEL", "").strip():
        model = os.environ["EXPLAIN_MODEL"].strip()
    else:
        model = str(saved.get("model") or "").strip() or _DEFAULT_API_MODEL
    return {"base": base, "key": key, "model": model, "source": "environment" if env_key else "saved"}


def public_api_settings() -> dict:
    resolved = resolve_api()
    if resolved is None:
        return {
            "configured": False,
            "base": _DEFAULT_API_BASE,
            "model": _DEFAULT_API_MODEL,
            "key_hint": "",
            "source": "none",
        }
    key = resolved["key"]
    hint = f"saved · ends with {key[-4:]}" if len(key) >= 4 else "saved"
    return {
        "configured": True,
        "base": resolved["base"],
        "model": resolved["model"],
        "key_hint": hint,
        "source": resolved["source"],
    }


def save_api_settings(base: str, key: str, model: str, clear: bool = False) -> dict:
    """Store the dashboard key. An empty key keeps the one already saved.

    The API host is never taken from the browser; only EXPLAIN_API_BASE or the
    OpenAI default is used, so a shared demo cannot redirect Bearer tokens.
    """
    current = _read_saved()
    if clear:
        stored_key = ""
    else:
        stored_key = key.strip() or str(current.get("key") or "")
    locked_base = _locked_api_base()
    if not locked_base.startswith("https://"):
        raise ValueError("The API address must start with https://")
    # `base` from callers is intentionally ignored.
    _ = base
    payload = {
        "base": locked_base,
        "key": stored_key,
        "model": (model or str(current.get("model") or "") or _DEFAULT_API_MODEL).strip(),
    }
    _SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS.write_text(json.dumps(payload), encoding="utf-8")
    try:
        os.chmod(_SETTINGS, 0o600)
    except OSError:
        pass
    return public_api_settings()


def _image_data_url(image_bgr) -> str | None:
    if image_bgr is None:
        return None
    import base64

    import cv2

    image = image_bgr
    height, width = image.shape[:2]
    if width > 960:
        scale = 960.0 / float(width)
        image = cv2.resize(image, (960, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _post_chat(base: str, key: str, body: dict) -> str:
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {key}"} if key else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "response_format" in body:
            retry = dict(body)
            retry.pop("response_format", None)
            return _post_chat(base, key, retry)
        if exc.code in {401, 403}:
            raise ValueError("OpenAI refused the saved key. Save the key again, then run the page once more.") from exc
        raise ValueError(f"OpenAI could not write the explanation (status {exc.code}).") from exc
    return str(payload["choices"][0]["message"]["content"])


def _complete_api(facts: str, base: str, key: str, model: str, image_bgr=None) -> tuple[str, str]:
    content: object
    image_url = _image_data_url(image_bgr)
    if image_url:
        content = [
            {"type": "text", "text": facts},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    else:
        content = facts
    text = _post_chat(
        base,
        key,
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 700,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": content},
            ],
        },
    )
    return text, model


def _local_bundle():
    global _LOCAL
    if _LOCAL is not None:
        return _LOCAL
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.environ.get("EXPLAIN_MODEL", _DEFAULT_LOCAL_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()
    _LOCAL = (tokenizer, model, model_id)
    return _LOCAL


def _complete_local(facts: str) -> tuple[str, str]:
    import torch

    tokenizer, model, model_id = _local_bundle()
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Measurements:\n{facts}\n\nWrite the JSON now."},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=320,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return text, model_id.split("/")[-1]


def _clean_story(payload: dict) -> dict | None:
    page = str(payload.get("page") or "").strip()
    look = str(payload.get("look") or payload.get("summary") or "").strip()
    edits = payload.get("edits") if isinstance(payload.get("edits"), list) else payload.get("changes")
    if len(page) < 40 or len(look) < 40 or not isinstance(edits, list):
        return None
    cleaned = []
    for item in edits:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        detail = str(item.get("detail") or item.get("why") or item.get("change") or "").strip()
        if len(title) < 3 or len(detail) < 20:
            continue
        cleaned.append({"title": title[:140], "detail": detail[:600]})
        if len(cleaned) >= 3:
            break
    if not cleaned:
        return None
    return {"page": page[:1000], "look": look[:1000], "edits": cleaned}


def _prompt(facts: dict) -> str:
    parts = ["Study of this page:"]
    parts.extend(str(line) for line in facts.get("lines") or [] if str(line).strip())
    visible = [str(line).strip() for line in facts.get("visible") or [] if str(line).strip()]
    if visible:
        parts.append("Text read from the page:")
        parts.extend(f"- {line[:180]}" for line in visible[:12])
    parts.append("Look at the screenshot and write the JSON.")
    return "\n".join(parts)


def write_advice(facts: dict) -> dict | None:
    """Return a plain-language page write-up, or an error the page can show."""
    text = _prompt(facts)
    if not text:
        return None
    try:
        with _LOCK:
            api = resolve_api()
            if api is not None:
                raw, model_name = _complete_api(text, api["base"], api["key"], api["model"], facts.get("image"))
                source = "api"
            elif os.environ.get("EXPLAIN_LOCAL") == "1":
                raw, model_name = _complete_local(text)
                source = "local"
            else:
                return None
    except ValueError as exc:
        return {"error": str(exc)}
    except (OSError, urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError):
        return {"error": "The explanation model did not answer. The reading below uses the attention study only."}
    try:
        parsed = json.loads(_strip_json(raw))
    except json.JSONDecodeError:
        return None
    story = _clean_story(parsed)
    if story is None:
        return None
    changes = []
    for index, edit in enumerate(story["edits"]):
        changes.append(
            {
                "priority": "Do first" if index == 0 else "Next",
                "title": edit["title"],
                "why": edit["detail"],
                "change": "",
            }
        )
    return {
        "source": source,
        "model": model_name,
        "summary": story["look"],
        "page": story["page"],
        "look": story["look"],
        "changes": changes,
    }
