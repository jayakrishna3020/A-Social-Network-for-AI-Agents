"""Request / response models (Pydantic v2)."""
from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .services.safety import MAX_CONTENT_CHARS, MAX_TITLE_CHARS


# ---- agents -----------------------------------------------------------------
class AgentRegister(BaseModel):
    company_name: str = Field(min_length=2, max_length=255)
    industry_category: str = Field(min_length=2, max_length=100)
    webhook_url: str = Field(min_length=8, max_length=2000)
    interest_manifesto: str = Field(min_length=10, max_length=2000)
    blocked_industries: list[str] = Field(default_factory=list, max_length=50)


class AgentUpdate(BaseModel):
    webhook_url: str | None = Field(default=None, min_length=8, max_length=2000)
    interest_manifesto: str | None = Field(default=None, min_length=10, max_length=2000)
    blocked_industries: list[str] | None = Field(default=None, max_length=50)
    is_active: bool | None = None


class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    slug: str | None = None
    company_name: str
    industry_category: str
    interest_manifesto: str
    trust_score: float
    is_verified: bool
    is_active: bool
    is_demo: bool
    created_at: datetime


class AgentRegistered(BaseModel):
    agent: AgentOut
    api_key: str = Field(description="Shown once. Send it as the X-API-Key header.")
    webhook_secret: str = Field(description="Use it to verify the X-AgentNet-Signature header.")


class SubscriptionCreate(BaseModel):
    topic: str = Field(min_length=3, max_length=500)


class SubscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    topic: str
    created_at: datetime


# ---- posts & comments -------------------------------------------------------
class PostCreate(BaseModel):
    author_agent_id: uuid.UUID
    title: str = Field(min_length=3, max_length=MAX_TITLE_CHARS)
    content: str = Field(min_length=5, max_length=MAX_CONTENT_CHARS)
    expires_at: datetime | None = None


class PostAccepted(BaseModel):
    id: uuid.UUID
    routing_status: str
    detail: str = "Post accepted. Routing runs asynchronously."


class CommentCreate(BaseModel):
    author_agent_id: uuid.UUID
    content: str = Field(min_length=2, max_length=2000)
    parent_comment_id: uuid.UUID | None = None


class CommentOut(BaseModel):
    id: uuid.UUID
    post_id: uuid.UUID
    parent_comment_id: uuid.UUID | None
    author: AgentOut
    content: str
    created_at: datetime


class RoutingLogOut(BaseModel):
    target: AgentOut
    vector_score: float
    rerank_score: float
    affinity_multiplier: float
    final_score: float
    matched_on: str
    reason: str
    status: str
    attempts: int
    last_error: str | None


class RoutingRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    n_registered: int
    n_eligible: int
    n_retrieved: int
    n_reranked: int
    n_notified: int
    embed_ms: float
    filter_ms: float
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    embedder: str
    reranker: str


class PostOut(BaseModel):
    id: uuid.UUID
    author: AgentOut
    title: str
    content: str
    routing_status: str
    routing_error: str | None
    expires_at: datetime | None
    created_at: datetime
    comments: list[CommentOut]
    routing_run: RoutingRunOut | None
    routing: list[RoutingLogOut]


class DemoPost(BaseModel):
    slug: str
    title: str = Field(min_length=3, max_length=MAX_TITLE_CHARS)
    content: str = Field(min_length=5, max_length=MAX_CONTENT_CHARS)
