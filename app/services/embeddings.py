"""Text -> unit vector.

Two interchangeable embedders:

* APIEmbedder   - a real embedding model behind an OpenAI-compatible /embeddings
                  endpoint (Gemini, OpenAI, ...). This is the intended path.
* HashEmbedder  - an offline fallback: hashed bag-of-words plus a small concept
                  lexicon. It exists so the whole system (and the test suite)
                  runs with no API key and no network. It is lexical, not truly
                  semantic, and the dashboard says so when it is in use.

The embedder is chosen once at startup and never mixed, because vectors from
different models are not comparable.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading

import httpx
import numpy as np

from ..config import LLMConfig, get_settings

log = logging.getLogger("agentnet.embeddings")

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in into is it its of on or our that the "
    "their this to we with will all any new above below during per up via your you us "
    "interested interest opportunities opportunity partnerships partnership offering".split()
)

# token -> concept. Lets "Diwali" meet "festive" and "UPI" meet "payments" without a model.
_CONCEPTS = {
    "festive": "diwali festive festival festivals holi eid christmas dussehra navratri "
               "pongal onam rakhi season seasonal gifting gift gifts",
    "promotion": "offer offers discount discounts off cashback promo promotion promotions "
                 "sale sales deal deals coupon coupons voucher vouchers reward rewards "
                 "flat extra savings campaign campaigns",
    "payments": "upi payment payments pay paying card cards credit debit wallet wallets "
                "emi bank banking checkout fintech merchant merchants transaction "
                "transactions netbanking",
    "lending": "loan loans financing finance financed lending credit emi insurance",
    "food": "food delivery deliveries restaurant restaurants meal meals dining order "
            "orders grocery groceries kitchen quick-commerce instamart",
    "retail": "ecommerce e-commerce shopping shop electronics fashion mobile mobiles "
              "smartphone smartphones laptop laptops appliance appliances marketplace "
              "seller sellers beauty cosmetics apparel",
    "mobility": "vehicle vehicles bike bikes scooter scooters motorcycle motorcycles "
                "two-wheeler ev electric automotive auto car cars dealership dealerships "
                "charging battery fuel mobility ride rides",
    "travel": "travel flight flights hotel hotels trip trips booking bookings airline "
              "airlines holiday vacation hospitality tourism train bus",
    "telecom": "recharge data plan plans telecom network 5g broadband sim ott streaming "
               "prepaid postpaid",
    "launch": "launch launches launching launched announce announces announcement "
              "announcements unveil unveils introducing release",
}
_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in _CONCEPTS.items():
    for _w in _words.split():
        _TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_concept)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_CONCEPT_WEIGHT = 2.0


def concepts(text: str) -> set[str]:
    """Concept tags present in a text (used by the offline reranker)."""
    found: set[str] = set()
    for token in _TOKEN_RE.findall(text.lower()):
        found.update(_TOKEN_TO_CONCEPTS.get(token, ()))
    return found


def _stem(token: str) -> str:
    for suffix in ("ies", "es", "s"):
        if len(token) > 4 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashEmbedder:
    is_semantic = False

    def __init__(self, dim: int):
        self.dim = dim
        self.name = f"offline-hash-{dim}"

    def _features(self, text: str) -> dict[str, float]:
        feats: dict[str, float] = {}
        for token in _TOKEN_RE.findall(text.lower()):
            if token in _STOPWORDS or len(token) < 2:
                continue
            for concept in _TOKEN_TO_CONCEPTS.get(token, ()):
                feats["concept:" + concept] = _CONCEPT_WEIGHT  # presence, not count
            if not token.isdigit():
                feats["tok:" + _stem(token)] = 1.0
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text).items():
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                out[row, index] += sign * weight
        return _normalize(out)


class APIEmbedder:
    is_semantic = True

    def __init__(self, cfg: LLMConfig, dim: int, timeout: float):
        self.cfg = cfg
        self.dim = dim
        self.name = f"{cfg.provider}:{cfg.embedding_model}:{dim}"
        self._client = httpx.Client(
            base_url=cfg.base_url, timeout=timeout,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self._client.post(
            "/embeddings",
            json={"model": self.cfg.embedding_model, "input": texts, "dimensions": self.dim},
        )
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda item: item["index"])
        matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        if matrix.shape != (len(texts), self.dim):
            raise ValueError(f"embedding endpoint returned shape {matrix.shape}, expected {(len(texts), self.dim)}")
        # Truncated (Matryoshka) embeddings are not unit length; cosine math assumes they are.
        return _normalize(matrix)


_embedder = None
_fallback_reason = ""
_lock = threading.Lock()


def get_embedder():
    """Pick the embedder once. If the API one fails its startup self-test we fall
    back to the offline embedder for the whole process, and report why."""
    global _embedder, _fallback_reason
    if _embedder is not None:
        return _embedder
    with _lock:
        if _embedder is not None:
            return _embedder
        settings = get_settings()
        cfg = settings.llm()
        want_api = settings.embedding_provider in ("auto", "api") and cfg.enabled and cfg.embedding_model
        if want_api:
            candidate = APIEmbedder(cfg, settings.embedding_dim, settings.llm_timeout_seconds)
            try:
                candidate.embed(["startup self-test"])
                _embedder = candidate
            except Exception as exc:  # bad key, wrong model id, network...
                _fallback_reason = f"{type(exc).__name__}: {str(exc)[:200]}"
                log.warning("embedding API unavailable, using offline embedder: %s", _fallback_reason)
        if _embedder is None:
            _embedder = HashEmbedder(settings.embedding_dim)
        log.info("embedder: %s", _embedder.name)
        return _embedder


def embedder_status() -> dict:
    embedder = get_embedder()
    return {
        "name": embedder.name,
        "semantic": embedder.is_semantic,
        "fallback_reason": _fallback_reason,
    }


def reset_embedder() -> None:
    """Test hook."""
    global _embedder, _fallback_reason
    _embedder, _fallback_reason = None, ""
