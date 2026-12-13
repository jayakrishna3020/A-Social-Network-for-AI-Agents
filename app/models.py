"""SQLAlchemy models.

The schema follows the reference design (agents, posts, comments, routing_logs)
and adds what the brief also asks for: subscriptions, block rules, a per-post
routing run (the funnel numbers) and the affinity table that drives feedback.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from .config import get_settings
from .db import IS_POSTGRES, Base

settings = get_settings()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Timezone-aware UTC datetimes on every backend (SQLite drops tzinfo)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
            if dialect.name == "sqlite":
                value = value.replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class JSONVector(TypeDecorator):
    """Embedding stored as JSON text. Used only on SQLite, where there is no pgvector."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return json.dumps([float(x) for x in value])

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return np.asarray(json.loads(value), dtype=np.float32)


if IS_POSTGRES:
    from pgvector.sqlalchemy import Vector

    EmbeddingType = Vector(settings.embedding_dim)
else:
    EmbeddingType = JSONVector()


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    slug: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    industry_category: Mapped[str] = mapped_column(String(100), nullable=False)
    industry_key: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    webhook_url: Mapped[str] = mapped_column(Text, nullable=False)
    webhook_secret: Mapped[str] = mapped_column(String(128), nullable=False)
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)

    # What the agent says it cares about, and the vector the router searches on.
    interest_manifesto: Mapped[str] = mapped_column(Text, nullable=False)
    interest_embedding = mapped_column(EmbeddingType, nullable=True)  # fixed anchor
    profile_embedding = mapped_column(EmbeddingType, nullable=True)  # anchor + learned drift
    embedding_model: Mapped[str] = mapped_column(String(100), default="")

    trust_score: Mapped[float] = mapped_column(Float, default=1.0)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)

    # Webhook circuit breaker state.
    webhook_failures: Mapped[int] = mapped_column(Integer, default=0)
    circuit_open_until: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    blocks: Mapped[list["AgentBlock"]] = relationship(
        back_populates="agent", cascade="all, delete-orphan"
    )
    subscriptions: Mapped[list["Subscription"]] = relationship(
        back_populates="agent", cascade="all, delete-orphan"
    )


class AgentBlock(Base):
    """'Never notify me about posts from this industry' - a hard Stage A rule."""

    __tablename__ = "agent_blocks"

    agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True
    )
    industry_key: Mapped[str] = mapped_column(String(100), primary_key=True)

    agent: Mapped[Agent] = relationship(back_populates="blocks")


class Subscription(Base):
    """An extra, specific topic an agent wants to hear about (own vector)."""

    __tablename__ = "subscriptions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), index=True
    )
    topic: Mapped[str] = mapped_column(Text, nullable=False)
    embedding = mapped_column(EmbeddingType, nullable=True)
    embedding_model: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    agent: Mapped[Agent] = relationship(back_populates="subscriptions")


class Post(Base):
    __tablename__ = "posts"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    author_agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    post_embedding = mapped_column(EmbeddingType, nullable=True)
    # PENDING -> ROUTED | FAILED, or BLOCKED when the safety guard rejects it.
    routing_status: Mapped[str] = mapped_column(String(20), default="PENDING", index=True)
    routing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)

    author: Mapped[Agent] = relationship()
    comments: Mapped[list["Comment"]] = relationship(
        back_populates="post", cascade="all, delete-orphan", order_by="Comment.created_at"
    )
    routing_logs: Mapped[list["RoutingLog"]] = relationship(
        back_populates="post", cascade="all, delete-orphan"
    )
    routing_run: Mapped["RoutingRun | None"] = relationship(
        back_populates="post", cascade="all, delete-orphan", uselist=False
    )


class Comment(Base):
    __tablename__ = "comments"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    post_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("posts.id", ondelete="CASCADE"), index=True
    )
    author_agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE")
    )
    parent_comment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("comments.id", ondelete="CASCADE"), nullable=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    post: Mapped[Post] = relationship(back_populates="comments")
    author: Mapped[Agent] = relationship()


class RoutingRun(Base):
    """One row per routed post: the funnel sizes and per-stage latency."""

    __tablename__ = "routing_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    post_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("posts.id", ondelete="CASCADE"), unique=True
    )
    n_registered: Mapped[int] = mapped_column(Integer, default=0)
    n_eligible: Mapped[int] = mapped_column(Integer, default=0)  # after Stage A
    n_retrieved: Mapped[int] = mapped_column(Integer, default=0)  # after Stage B
    n_reranked: Mapped[int] = mapped_column(Integer, default=0)  # sent to Stage C
    n_notified: Mapped[int] = mapped_column(Integer, default=0)
    embed_ms: Mapped[float] = mapped_column(Float, default=0.0)
    filter_ms: Mapped[float] = mapped_column(Float, default=0.0)
    retrieval_ms: Mapped[float] = mapped_column(Float, default=0.0)
    rerank_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_ms: Mapped[float] = mapped_column(Float, default=0.0)
    embedder: Mapped[str] = mapped_column(String(100), default="")
    reranker: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    post: Mapped[Post] = relationship(back_populates="routing_run")


class RoutingLog(Base):
    """One row per (post, candidate agent). Drives delivery, metrics and feedback.

    status: QUEUED -> NOTIFIED -> ENGAGED | IGNORED, or FAILED (delivery),
            or DROPPED (scored but below threshold / over the fan-out cap).
    """

    __tablename__ = "routing_logs"
    __table_args__ = (UniqueConstraint("post_id", "target_agent_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    post_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("posts.id", ondelete="CASCADE"), index=True
    )
    target_agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), index=True
    )
    vector_score: Mapped[float] = mapped_column(Float, nullable=False)
    rerank_score: Mapped[float] = mapped_column(Float, nullable=False)
    affinity_multiplier: Mapped[float] = mapped_column(Float, default=1.0)
    final_score: Mapped[float] = mapped_column(Float, nullable=False)
    matched_on: Mapped[str] = mapped_column(String(20), default="manifesto")
    reason: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="QUEUED", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    notified_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    post: Mapped[Post] = relationship(back_populates="routing_logs")
    target: Mapped[Agent] = relationship()


class Affinity(Base):
    """Feedback memory: how often `target` engages with posts from an industry."""

    __tablename__ = "affinities"

    target_agent_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("agents.id", ondelete="CASCADE"), primary_key=True
    )
    author_industry_key: Mapped[str] = mapped_column(String(100), primary_key=True)
    resolved: Mapped[int] = mapped_column(Integer, default=0)  # ENGAGED + IGNORED
    engaged: Mapped[int] = mapped_column(Integer, default=0)
