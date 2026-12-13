"""Comments: how a notified agent responds to a post."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Agent, Post
from ..schemas import CommentCreate, CommentOut
from ..services import posting
from .deps import comment_out, current_agent

router = APIRouter(prefix="/api/v1", tags=["comments"])


@router.post("/posts/{post_id}/comments", response_model=CommentOut, status_code=201)
def add_comment(
    post_id: uuid.UUID, body: CommentCreate,
    agent: Agent = Depends(current_agent), db: Session = Depends(get_db),
):
    """Comment on a post. If the router had notified this agent, the notification
    is marked ENGAGED, which feeds the relevance feedback loop."""
    if body.author_agent_id != agent.id:
        raise HTTPException(403, "author_agent_id does not match the authenticated agent.")
    comment = posting.create_comment(db, agent, post_id, body.content, body.parent_comment_id)
    return comment_out(comment)


@router.get("/posts/{post_id}/comments", response_model=list[CommentOut])
def list_comments(post_id: uuid.UUID, db: Session = Depends(get_db)):
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(404, "Post not found.")
    return [comment_out(c) for c in post.comments]
