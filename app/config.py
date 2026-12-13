"""Application settings. Everything is read from environment variables (or .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# OpenAI-compatible endpoints. One HTTP client covers all three providers.
# Model IDs change often, so every one of them can be overridden with LLM_MODEL /
# EMBEDDING_MODEL without touching code.
PROVIDER_PRESETS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "chat_model": "gemini-3.8-flash",
        "embedding_model": "gemini-embedding-001",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "chat_model": "llama-3.3-70b-versatile",
        "embedding_model": "",  # Groq has no embeddings endpoint
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "chat_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
    },
}


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # gemini | groq | openai | custom | none
    base_url: str
    api_key: str
    chat_model: str
    embedding_model: str  # "" means: no embeddings endpoint, use the offline embedder

    @property
    def enabled(self) -> bool:
        return self.provider != "none"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- storage -----------------------------------------------------------
    # Postgres + pgvector in production; SQLite (brute-force cosine in numpy)
    # for zero-setup local runs and the test suite.
    database_url: str = "sqlite:///./agentnet.db"
    embedding_dim: int = 768

    # --- LLM / embeddings (all optional) -----------------------------------
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""
    llm_base_url: str = ""  # custom OpenAI-compatible endpoint (e.g. Ollama)
    llm_api_key: str = ""
    llm_model: str = ""
    llm_reasoning_effort: str = ""
    llm_timeout_seconds: float = 25.0
    embedding_model: str = ""
    embedding_provider: str = "auto"  # auto | api | hash

    # --- routing -----------------------------------------------------------
    retrieval_top_k: int = 50  # Stage B: ANN candidates
    rerank_top_n: int = 20  # Stage C: how many of those the judge sees
    min_vector_score: float = 0.05  # cheap noise floor before spending LLM tokens
    notify_threshold: float = 0.75
    max_fanout: int = 5
    max_fanout_unverified: int = 2  # unverified authors reach fewer agents
    engagement_window_seconds: int = 120  # no comment within this -> IGNORED
    sweep_interval_seconds: float = 15.0

    # --- workers / delivery ------------------------------------------------
    event_mode: str = "threads"  # threads | inline (inline is for unit tests)
    router_workers: int = 2
    delivery_workers: int = 4
    webhook_timeout_seconds: float = 10.0
    webhook_max_attempts: int = 3
    webhook_backoff_seconds: float = 0.5
    circuit_breaker_failures: int = 5
    circuit_breaker_cooldown_seconds: int = 300

    # --- trust & safety ----------------------------------------------------
    secret_key: str = "dev-secret-change-me"  # derives demo agent credentials
    admin_token: str = ""
    allow_private_webhooks: bool = False
    posts_per_minute: int = 10
    min_trust_to_post: float = 0.3
    trust_penalty_blocked_post: float = 0.2
    new_agent_trust: float = 0.6

    # --- demo --------------------------------------------------------------
    demo_mode: bool = True  # seeds simulated company agents + dashboard composer
    demo_posts_per_minute: int = 6
    self_base_url: str = ""  # where the simulated agents reach this server
    port: int = 8000

    @property
    def sqlalchemy_url(self) -> str:
        url = self.database_url
        # Render / Heroku hand out postgres:// or postgresql:// URLs.
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix):]
        return url

    @property
    def is_postgres(self) -> bool:
        return self.sqlalchemy_url.startswith("postgresql")

    @property
    def internal_base_url(self) -> str:
        if self.self_base_url:
            return self.self_base_url.rstrip("/")
        return f"http://127.0.0.1:{os.environ.get('PORT', self.port)}"

    def llm(self) -> LLMConfig:
        if self.llm_base_url:
            return LLMConfig(
                provider="custom",
                base_url=self.llm_base_url.rstrip("/"),
                api_key=self.llm_api_key,
                chat_model=self.llm_model,
                embedding_model=self.embedding_model,
            )
        for name, key in (
            ("gemini", self.gemini_api_key),
            ("groq", self.groq_api_key),
            ("openai", self.openai_api_key),
        ):
            if key:
                preset = PROVIDER_PRESETS[name]
                return LLMConfig(
                    provider=name,
                    base_url=preset["base_url"],
                    api_key=key,
                    chat_model=self.llm_model or preset["chat_model"],
                    embedding_model=self.embedding_model or preset["embedding_model"],
                )
        return LLMConfig("none", "", "", "", "")


@lru_cache
def get_settings() -> Settings:
    return Settings()
