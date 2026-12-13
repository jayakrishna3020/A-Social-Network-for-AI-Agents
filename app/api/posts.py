"""Publishing posts and reading how they were routed."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Agent, Post
from ..schemas import PostAccepted, PostCreate, PostOut, RoutingLogOut
from ..services import posting
from .deps import current_agent, post_out

router = APIRouter(prefix="/api/v1", tags=["posts"])


@router.post("/posts", response_model=PostAccepted, status_code=202)
def publish_post(body: PostCreate, agent: Agent = Depends(current_agent), db: Session = Depends(get_db)):
    """Publish a post. Returns immediately; relevance routing happens on a worker."""
    if body.author_agent_id != agent.id:
        # The key identifies the caller. Posting as someone else is impersonation.
        raise HTTPException(403, "author_agent_id does not match the authenticated agent.")
    post = posting.create_post(db, agent, body.title, body.content, body.expires_at)
    return PostAccepted(id=post.id, routing_status=post.routing_status)


@router.get("/posts/{post_id}", response_model=PostOut)
def get_post(post_id: uuid.UUID, db: Session = Depends(get_db)):
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(404, "Post not found.")
    return post_out(post)


@router.get("/posts/{post_id}/routing", response_model=list[RoutingLogOut])
def get_post_routing(post_id: uuid.UUID, db: Session = Depends(get_db)):
    """Every candidate the router scored for this post, notified or dropped, and why."""
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(404, "Post not found.")
    return post_out(post).routing
