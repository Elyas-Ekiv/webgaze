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
    "You help a person edit a webpage so the important part gets seen. "
    "You receive measurements from an explainable saliency check. "
    "Reply with JSON only, no markdown. "
    'Schema: {"summary": string, "changes": [{"title": string, "why": string}]}. '
    "Write exactly 2 changes. The actions are already decided, so only explain them. "
    "The summary is one sentence that names the first edit and includes one decimal. "
    "Each why is one full sentence and must include a decimal copied from the measurements, "
    'for example "That block averages 0.33 now and 0.62 after the move." '
    "Do not invent regions or numbers. Do not change the edit titles you are given. "
    "A score labeled now is the current score. A score labeled after the move is the result of that move."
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


def resolve_api() -> dict | None:
    """OpenAI-compatible settings. Environment key wins over the dashboard file."""
    saved = _read_saved()
    env_key = os.environ.get("EXPLAIN_API_KEY", "").strip()
    env_base = os.environ.get("EXPLAIN_API_BASE", "").strip()
    key = env_key or str(saved.get("key") or "").strip()
    if not key:
        return None
    base = (env_base or str(saved.get("base") or "").strip() or _DEFAULT_API_BASE).rstrip("/")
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
    """Store the dashboard key. An empty key keeps the one already saved."""
    current = _read_saved()
    if clear:
        stored_key = ""
    else:
        stored_key = key.strip() or str(current.get("key") or "")
    payload = {
        "base": (base or str(current.get("base") or "") or _DEFAULT_API_BASE).strip().rstrip("/"),
        "key": stored_key,
        "model": (model or str(current.get("model") or "") or _DEFAULT_API_MODEL).strip(),
    }
    if payload["base"] and not payload["base"].startswith("https://"):
        raise ValueError("The API address must start with https://")
    _SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS.write_text(json.dumps(payload), encoding="utf-8")
    try:
        os.chmod(_SETTINGS, 0o600)
    except OSError:
        pass
    return public_api_settings()


def _complete_api(facts: str, base: str, key: str, model: str) -> tuple[str, str]:
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 220,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"Measurements:\n{facts}\n\nWrite the JSON now."},
            ],
        }
    ).encode()
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {key}"} if key else {}),
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        payload = json.loads(response.read().decode())
    text = payload["choices"][0]["message"]["content"]
    return str(text), model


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
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return text, model_id.split("/")[-1]


def write_advice(facts: dict) -> dict | None:
    """Return AI summary and changes, or None when the model cannot answer."""
    text = _facts_text(facts)
    if not text:
        return None
    try:
        with _LOCK:
            api = resolve_api()
            if api is not None:
                raw, model_name = _complete_api(text, api["base"], api["key"], api["model"])
                source = "api"
            else:
                raw, model_name = _complete_local(text)
                source = "local"
    except (OSError, urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError, ValueError):
        return None
    try:
        parsed = json.loads(_strip_json(raw))
    except json.JSONDecodeError:
        return None
    cleaned = _clean_changes(parsed, text)
    if cleaned is None:
        return None
    for index, title in enumerate(facts.get("titles") or []):
        if index < len(cleaned["changes"]) and title:
            cleaned["changes"][index]["title"] = str(title)[:120]
    for index, action in enumerate(facts.get("actions") or []):
        if index < len(cleaned["changes"]) and action:
            cleaned["changes"][index]["change"] = str(action)[:320]
    return {
        "source": source,
        "model": model_name,
        "summary": cleaned["summary"],
        "changes": cleaned["changes"],
    }
