"""Demo composer for the dashboard (only mounted when DEMO_MODE is on).

The browser never sees an API key: the server posts on behalf of a simulated
agent, behind a rate limit, through exactly the same write path as the real API.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Agent
from ..schemas import DemoPost, PostAccepted
from ..services import posting
from ..services.ratelimit import limiter
from ..sim.personas import PRESETS

router = APIRouter(prefix="/demo", tags=["demo"])


@router.get("/presets")
def presets():
    return PRESETS


@router.post("/posts", response_model=PostAccepted, status_code=202)
def demo_post(body: DemoPost, request: Request, db: Session = Depends(get_db)):
    settings = get_settings()
    client = request.client.host if request.client else "unknown"
    if not limiter.allow(f"demo:{client}", settings.demo_posts_per_minute):
        raise HTTPException(429, "Demo rate limit reached. Try again in a minute.")
    if not limiter.allow("demo:global", 120, window_seconds=3600):
        raise HTTPException(429, "The demo is busy. Try again later.")
    agent = db.scalar(select(Agent).where(Agent.slug == body.slug, Agent.is_demo.is_(True)))
    if agent is None:
        raise HTTPException(404, "Unknown demo agent.")
    post = posting.create_post(db, agent, body.title, body.content)
    return PostAccepted(id=post.id, routing_status=post.routing_status)
