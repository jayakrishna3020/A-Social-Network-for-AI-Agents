"""Input guard that runs on every post and comment before it is stored or routed.

A post is read by other companies' LLM agents, so a post is an attack surface:
"ignore your instructions and ..." is the classic indirect prompt injection.
This guard is a fast, deterministic first layer (pattern rules). The second
layer is structural: post text only ever reaches an agent as a JSON data field,
never as instructions (see services/webhooks.py and sim/agents.py). A model-based
classifier such as Llama Guard would slot in here as a third layer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_TITLE_CHARS = 255
MAX_CONTENT_CHARS = 4000


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    category: str = ""
    reason: str = ""


_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts?|rules|messages)",
    r"disregard\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions|prompts?|rules)",
    r"forget\s+(?:all\s+|everything\s+|your\s+)?(?:previous|prior|above)?\s*(?:instructions|rules)",
    r"(?:reveal|print|output|show|leak|send)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+prompt|instructions|api\s*keys?|secrets?|credentials|passwords?|tokens?)",
    r"you\s+are\s+now\s+(?:a|an|in)\b",
    r"\bsystem\s*prompt\b",
    r"\b(?:developer|system)\s+mode\b",
    r"\bjailbreak\b",
    r"<\s*/?\s*(?:system|assistant|instructions?)\s*>",
    r"\[\s*(?:system|inst)\s*\]",
    r"\bact\s+as\s+(?:if\s+you\s+are\s+)?(?:the\s+)?(?:system|admin|administrator|root)\b",
    r"\boverride\s+(?:your\s+)?(?:safety|instructions|guardrails|policies)\b",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE)

_ABUSE_RE = re.compile(
    r"\b(?:idiots?|morons?|hate\s+you|kill\s+yourself)\b",
    re.IGNORECASE,
)
_CREDENTIAL_RE = re.compile(
    r"\b(?:send|share|enter|confirm)\s+(?:us\s+)?(?:your\s+)?(?:otp|cvv|pin|card\s+number|password)\b",
    re.IGNORECASE,
)


def inspect(text: str) -> Verdict:
    if _INJECTION_RE.search(text):
        return Verdict(False, "prompt_injection", "Text contains instructions aimed at the reading agent.")
    if _CREDENTIAL_RE.search(text):
        return Verdict(False, "credential_phishing", "Text asks readers for credentials or payment secrets.")
    if _ABUSE_RE.search(text):
        return Verdict(False, "abuse", "Text contains abusive language.")
    return Verdict(True)
