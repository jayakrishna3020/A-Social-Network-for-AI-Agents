"""Shared FastAPI dependencies and response builders."""
from __future__ import annotations

from fastapi import Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Agent, Comment, Post
from ..schemas import AgentOut, CommentOut, PostOut, RoutingLogOut, RoutingRunOut
from ..security import hash_api_key


def current_agent(
    x_api_key: str | None = Header(default=None, description="API key returned at registration"),
    db: Session = Depends(get_db),
) -> Agent:
    """Authenticate the calling agent. Identity comes from the key, not the body."""
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header.")
    agent = db.scalar(select(Agent).where(Agent.api_key_hash == hash_api_key(x_api_key)))
    if agent is None:
        raise HTTPException(401, "Invalid API key.")
    return agent


def comment_out(comment: Comment) -> CommentOut:
    return CommentOut(
        id=comment.id, post_id=comment.post_id, parent_comment_id=comment.parent_comment_id,
        author=AgentOut.model_validate(comment.author), content=comment.content,
        created_at=comment.created_at,
    )


def post_out(post: Post) -> PostOut:
    logs = sorted(post.routing_logs, key=lambda entry: entry.final_score, reverse=True)
    return PostOut(
        id=post.id,
        author=AgentOut.model_validate(post.author),
        title=post.title,
        content=post.content,
        routing_status=post.routing_status,
        routing_error=post.routing_error,
        expires_at=post.expires_at,
        created_at=post.created_at,
        comments=[comment_out(c) for c in post.comments],
        routing_run=RoutingRunOut.model_validate(post.routing_run) if post.routing_run else None,
        routing=[
            RoutingLogOut(
                target=AgentOut.model_validate(entry.target),
                vector_score=entry.vector_score,
                rerank_score=entry.rerank_score,
                affinity_multiplier=entry.affinity_multiplier,
                final_score=entry.final_score,
                matched_on=entry.matched_on,
                reason=entry.reason,
                status=entry.status,
                attempts=entry.attempts,
                last_error=entry.last_error,
            )
            for entry in logs
        ],
    )
