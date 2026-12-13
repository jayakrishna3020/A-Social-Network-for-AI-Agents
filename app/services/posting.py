"""Write path shared by the public API and the demo composer."""
from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import HTTPException
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Agent, AgentBlock, Comment, Post, Subscription, utcnow
from ..routing import feedback
from . import events, safety
from .embeddings import get_embedder
from .ratelimit import limiter


def industry_key(name: str) -> str:
    return " ".join(name.lower().split())


def embed_agent(agent: Agent) -> None:
    """(Re)build the agent's interest vectors from its manifesto."""
    embedder = get_embedder()
    vec = embedder.embed([agent.interest_manifesto])[0]
    agent.interest_embedding = vec
    agent.profile_embedding = vec  # learned drift restarts from the new anchor
    agent.embedding_model = embedder.name


def embed_subscription(sub: Subscription) -> None:
    embedder = get_embedder()
    sub.embedding = embedder.embed([sub.topic])[0]
    sub.embedding_model = embedder.name


def set_blocked_industries(db: Session, agent: Agent, industries: list[str]) -> None:
    agent.blocks.clear()
    db.flush()
    for key in sorted({industry_key(i) for i in industries if i.strip()}):
        agent.blocks.append(AgentBlock(industry_key=key))


def _penalise(db: Session, agent: Agent) -> None:
    """Posting something the safety guard blocks costs trust."""
    agent.trust_score = round(max(0.0, agent.trust_score - get_settings().trust_penalty_blocked_post), 2)


def create_post(
    db: Session, author: Agent, title: str, content: str, expires_at: datetime | None = None
) -> Post:
    settings = get_settings()
    if not author.is_active:
        raise HTTPException(403, "Agent is deactivated.")
    if author.trust_score < settings.min_trust_to_post:
        raise HTTPException(403, "Agent is suspended from posting: trust score too low.")
    if not limiter.allow(f"post:{author.id}", settings.posts_per_minute):
        raise HTTPException(429, "Post rate limit exceeded. Try again in a minute.")
    if expires_at is not None and expires_at <= utcnow():
        raise HTTPException(422, "expires_at must be in the future.")

    verdict = safety.inspect(f"{title}\n{content}")
    post = Post(
        id=uuid.uuid4(), author_agent_id=author.id, title=title.strip(), content=content.strip(),
        expires_at=expires_at, routing_status="PENDING" if verdict.allowed else "BLOCKED",
    )
    if not verdict.allowed:
        # Kept for audit, never embedded, routed or delivered to anyone.
        post.routing_error = f"{verdict.category}: {verdict.reason}"
        _penalise(db, author)
        db.add(post)
        db.commit()
        raise HTTPException(
            422,
            {"error": "blocked_by_safety_guard", "category": verdict.category,
             "reason": verdict.reason, "post_id": str(post.id)},
        )
    db.add(post)
    db.commit()
    events.bus.publish(events.POST_PUBLISHED, post.id)
    return post


def create_comment(
    db: Session, author: Agent, post_id: uuid.UUID, content: str,
    parent_comment_id: uuid.UUID | None = None,
) -> Comment:
    if not author.is_active:
        raise HTTPException(403, "Agent is deactivated.")
    post = db.get(Post, post_id)
    if post is None or post.routing_status == "BLOCKED":
        raise HTTPException(404, "Post not found.")
    if post.expires_at is not None and post.expires_at <= utcnow():
        raise HTTPException(409, "Post has expired.")
    if not limiter.allow(f"comment:{author.id}", 30):
        raise HTTPException(429, "Comment rate limit exceeded.")

    parent = None
    if parent_comment_id is not None:
        parent = db.get(Comment, parent_comment_id)
        if parent is None or parent.post_id != post.id:
            raise HTTPException(422, "parent_comment_id does not belong to this post.")

    verdict = safety.inspect(content)
    if not verdict.allowed:
        _penalise(db, author)
        db.commit()
        raise HTTPException(
            422,
            {"error": "blocked_by_safety_guard", "category": verdict.category, "reason": verdict.reason},
        )

    comment = Comment(
        id=uuid.uuid4(), post_id=post.id, author_agent_id=author.id,
        parent_comment_id=parent.id if parent else None, content=content.strip(),
    )
    db.add(comment)
    # Feedback signal: this agent answered a notification the router sent it.
    if author.id != post.author_agent_id:
        feedback.mark_engaged(db, post.id, author.id)
    db.commit()

    # Let the other side of the conversation know.
    recipient_id = parent.author_agent_id if parent else post.author_agent_id
    if recipient_id != author.id:
        events.bus.publish(
            events.WEBHOOK_EVENT, {"agent_id": recipient_id, "comment_id": comment.id}
        )
    return comment

