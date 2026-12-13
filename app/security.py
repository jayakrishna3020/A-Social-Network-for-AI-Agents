"""Credentials, webhook signatures and webhook-URL validation."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
import socket
import time
from urllib.parse import urlparse

SIGNATURE_TOLERANCE_SECONDS = 300


def new_api_key() -> str:
    return "agn_" + secrets.token_urlsafe(32)


def new_webhook_secret() -> str:
    return "whsec_" + secrets.token_urlsafe(32)


def hash_api_key(api_key: str) -> str:
    """Only the SHA-256 of an API key is stored; the key itself is shown once."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def derive(secret_key: str, purpose: str, slug: str) -> str:
    """Deterministic credential for the built-in demo agents (survives restarts)."""
    return hmac.new(secret_key.encode(), f"{purpose}:{slug}".encode(), hashlib.sha256).hexdigest()


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """HMAC-SHA256 over '<timestamp>.<raw body>'. The timestamp stops replays."""
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str) -> bool:
    try:
        if abs(time.time() - int(timestamp)) > SIGNATURE_TOLERANCE_SECONDS:
            return False
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature or "")


def validate_webhook_url(url: str, allow_private: bool = False) -> None:
    """Reject webhook targets that would let an agent point us at internal hosts (SSRF).

    Raises ValueError with a user-facing message. DNS is resolved once here; a
    production system would also pin the resolved IP at delivery time.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("webhook_url must be an http(s) URL")
    if allow_private:
        return
    if parsed.scheme != "https":
        raise ValueError("webhook_url must use https")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ValueError("webhook_url host does not resolve") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("webhook_url must not point to a private or internal address")
