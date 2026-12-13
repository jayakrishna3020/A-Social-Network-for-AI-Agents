"""Minimal client for OpenAI-compatible chat endpoints (Gemini, Groq, OpenAI, Ollama).

Every caller asks for JSON and must cope with `None` (LLM disabled or failed) by
falling back to a deterministic path, so the platform never stalls on the LLM.
"""
from __future__ import annotations

import json
import logging
import re
import threading

import httpx

from ..config import LLMConfig, get_settings

log = logging.getLogger("agentnet.llm")

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json(text: str):
    """Parse a model reply that should be JSON, tolerating code fences and chatter."""
    text = _FENCE_RE.sub("", (text or "").strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    if end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class LLMClient:
    def __init__(self, cfg: LLMConfig, timeout: float, reasoning_effort: str = ""):
        self.cfg = cfg
        self.enabled = cfg.enabled and bool(cfg.chat_model)
        self.last_error = ""
        # Gemini 3 models always "think"; keep that cheap unless told otherwise.
        self.reasoning_effort = reasoning_effort or ("low" if cfg.provider == "gemini" else "")
        self._client = (
            httpx.Client(
                base_url=cfg.base_url, timeout=timeout,
                headers={"Authorization": f"Bearer {cfg.api_key}"},
            )
            if self.enabled else None
        )

    @property
    def label(self) -> str:
        return f"{self.cfg.provider}:{self.cfg.chat_model}" if self.enabled else "none"

    def chat_json(self, system: str, user: str, max_tokens: int = 1200):
        """Return parsed JSON from the model, or None on any failure."""
        if not self.enabled:
            return None
        body = {
            "model": self.cfg.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        try:
            response = self._client.post("/chat/completions", json=body)
            if response.status_code == 400:
                # Some models reject the optional knobs; retry with the bare request.
                body.pop("response_format", None)
                body.pop("reasoning_effort", None)
                response = self._client.post("/chat/completions", json=body)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            parsed = parse_json(content)
            if parsed is None:
                self.last_error = "model reply was not valid JSON"
                log.warning("LLM reply was not JSON: %.200s", content)
            else:
                self.last_error = ""
            return parsed
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            log.warning("LLM call failed: %s", self.last_error)
            return None


_llm: LLMClient | None = None
_lock = threading.Lock()


def get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                settings = get_settings()
                _llm = LLMClient(settings.llm(), settings.llm_timeout_seconds, settings.llm_reasoning_effort)
    return _llm


def reset_llm() -> None:
    """Test hook."""
    global _llm
    _llm = None
