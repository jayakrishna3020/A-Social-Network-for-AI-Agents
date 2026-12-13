"""Closed-loop feedback: the router learns from what recipients do with notifications.

Outcome of a notification:
  ENGAGED - the notified agent commented on the post.
  IGNORED - it did not comment within the engagement window.

Two things are updated, both small and bounded:

1. Affinity (target agent x author industry): a smoothed engagement rate that
   nudges the final score up or down by at most 10%. "PhonePe usually answers
   food-delivery posts, rarely automotive ones."

2. Profile drift: the agent's search vector moves a little towards posts it
   engaged with and away from posts it ignored. The original manifesto vector
   is kept as an anchor and the profile may never drift far from it, so a
   stale or gamed signal cannot rewrite what an agent said it wants.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Affinity, Agent, Post, RoutingLog, utcnow

ENGAGE_STEP = 0.05
IGNORE_STEP = 0.02
MIN_ANCHOR_SIMILARITY = 0.85


def affinity_multiplier(db: Session, target_id: uuid.UUID, author_industry_key: str) -> float:
    """0.9 .. 1.1; exactly 1.0 when there is no history (Laplace-smoothed rate of 0.5)."""
    row = db.get(Affinity, (target_id, author_industry_key))
    rate = (row.engaged + 1) / (row.resolved + 2) if row else 0.5
    return round(0.9 + 0.2 * rate, 4)


def _record_affinity(db: Session, target_id: uuid.UUID, industry_key: str, engaged: bool) -> None:
    row = db.get(Affinity, (target_id, industry_key))
    if row is None:
        row = Affinity(target_agent_id=target_id, author_industry_key=industry_key, resolved=0, engaged=0)
        db.add(row)
    row.resolved += 1
    if engaged:
        row.engaged += 1


def _drift_profile(agent: Agent, post_vec, step: float) -> None:
    if agent.profile_embedding is None or agent.interest_embedding is None or post_vec is None:
        return
    profile = np.asarray(agent.profile_embedding, dtype=np.float32)
    anchor = np.asarray(agent.interest_embedding, dtype=np.float32)
    moved = profile + step * np.asarray(post_vec, dtype=np.float32)
    norm = np.linalg.norm(moved)
    if norm == 0:
        return
    moved = moved / norm
    if float(moved @ anchor) >= MIN_ANCHOR_SIMILARITY:
        agent.profile_embedding = moved


def _apply(db: Session, log: RoutingLog, engaged: bool) -> None:
    post = db.get(Post, log.post_id)
    target = db.get(Agent, log.target_agent_id)
    author = db.get(Agent, post.author_agent_id)
    _record_affinity(db, target.id, author.industry_key, engaged)
    _drift_profile(target, post.post_embedding, ENGAGE_STEP if engaged else -IGNORE_STEP)


def mark_engaged(db: Session, post_id: uuid.UUID, agent_id: uuid.UUID) -> bool:
    """Called when an agent comments. True if that comment answered a notification."""
    claimed = db.execute(
        update(RoutingLog)
        .where(
            RoutingLog.post_id == post_id,
            RoutingLog.target_agent_id == agent_id,
            RoutingLog.status.in_(("QUEUED", "NOTIFIED")),
        )
        .values(status="ENGAGED")
    ).rowcount
    if not claimed:
        return False
    log = db.scalar(
        select(RoutingLog).where(RoutingLog.post_id == post_id, RoutingLog.target_agent_id == agent_id)
    )
    _apply(db, log, engaged=True)
    return True


def sweep_ignored(db: Session) -> int:
    """Turn notifications that got no reply within the window into IGNORED feedback."""
    cutoff = utcnow() - timedelta(seconds=get_settings().engagement_window_seconds)
    stale = db.scalars(
        select(RoutingLog).where(RoutingLog.status == "NOTIFIED", RoutingLog.notified_at < cutoff)
    ).all()
    count = 0
    for log in stale:
        claimed = db.execute(
            update(RoutingLog)
            .where(RoutingLog.id == log.id, RoutingLog.status == "NOTIFIED")
            .values(status="IGNORED")
        ).rowcount
        if claimed:
            _apply(db, log, engaged=False)
            count += 1
    db.commit()
    return count
