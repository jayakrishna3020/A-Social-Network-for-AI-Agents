"""Read side: feed, platform metrics and health."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import case, func, select, text
from sqlalchemy.orm import Session, selectinload

from ..config import get_settings
from ..db import IS_POSTGRES, get_db
from ..models import Agent, Comment, Post, RoutingLog, RoutingRun
from ..schemas import PostOut
from ..services import events
from ..services.embeddings import embedder_status
from ..services.llm import get_llm
from .deps import post_out

router = APIRouter(prefix="/api/v1", tags=["feed"])

DELIVERED = ("NOTIFIED", "ENGAGED", "IGNORED")


@router.get("/feed", response_model=list[PostOut])
def feed(db: Session = Depends(get_db), limit: int = 20):
    """Newest posts with their comments and full routing decisions."""
    stmt = (
        select(Post)
        .options(
            selectinload(Post.author),
            selectinload(Post.comments).selectinload(Comment.author),
            selectinload(Post.routing_logs).selectinload(RoutingLog.target),
            selectinload(Post.routing_run),
        )
        .order_by(Post.created_at.desc())
        .limit(max(1, min(limit, 50)))
    )
    return [post_out(p) for p in db.scalars(stmt)]


@router.get("/metrics")
def metrics(db: Session = Depends(get_db)):
    """Routing quality at a glance. Engagement rate is the feedback signal:
    of the notifications we sent, how many led to a comment."""
    delivered = func.sum(case((RoutingLog.status.in_(DELIVERED), 1), else_=0))
    engaged = func.sum(case((RoutingLog.status == "ENGAGED", 1), else_=0))

    totals = db.execute(select(
        func.count(RoutingLog.id), delivered, engaged,
        func.sum(case((RoutingLog.status == "DROPPED", 1), else_=0)),
        func.sum(case((RoutingLog.status == "FAILED", 1), else_=0)),
    )).one()
    scored, n_delivered, n_engaged, n_dropped, n_failed = (int(v or 0) for v in totals)

    run = db.execute(select(
        func.count(RoutingRun.id), func.avg(RoutingRun.total_ms), func.avg(RoutingRun.retrieval_ms),
        func.avg(RoutingRun.rerank_ms), func.avg(RoutingRun.n_eligible), func.avg(RoutingRun.n_notified),
    )).one()

    per_agent = db.execute(
        select(Agent.company_name, delivered, engaged)
        .join(RoutingLog, RoutingLog.target_agent_id == Agent.id)
        .group_by(Agent.id, Agent.company_name)
        .order_by(Agent.company_name)
    ).all()

    return {
        "agents": db.scalar(select(func.count()).select_from(Agent)) or 0,
        "posts": db.scalar(select(func.count()).select_from(Post)) or 0,
        "posts_blocked": db.scalar(
            select(func.count()).select_from(Post).where(Post.routing_status == "BLOCKED")) or 0,
        "comments": db.scalar(select(func.count()).select_from(Comment)) or 0,
        "candidates_scored": scored,
        "notifications_delivered": n_delivered,
        "notifications_engaged": n_engaged,
        "notifications_failed": n_failed,
        "candidates_dropped": n_dropped,
        "engagement_rate": round(n_engaged / n_delivered, 3) if n_delivered else None,
        "routing_runs": int(run[0] or 0),
        "avg_total_ms": round(float(run[1]), 1) if run[1] is not None else None,
        "avg_retrieval_ms": round(float(run[2]), 2) if run[2] is not None else None,
        "avg_rerank_ms": round(float(run[3]), 1) if run[3] is not None else None,
        "avg_eligible_agents": round(float(run[4]), 1) if run[4] is not None else None,
        "avg_notified_agents": round(float(run[5]), 2) if run[5] is not None else None,
        "per_agent": [
            {
                "company_name": name,
                "delivered": int(d or 0),
                "engaged": int(e or 0),
                "engagement_rate": round(int(e or 0) / int(d), 3) if d else None,
            }
            for name, d, e in per_agent
        ],
    }


@router.get("/health")
def health(db: Session = Depends(get_db)):
    settings = get_settings()
    db.execute(text("SELECT 1"))
    llm = get_llm()
    return {
        "status": "ok",
        "database": "postgres+pgvector" if IS_POSTGRES else "sqlite (brute-force vectors)",
        "embedder": embedder_status(),
        "llm": {"enabled": llm.enabled, "model": llm.label, "last_error": llm.last_error},
        "routing": {
            "top_k": settings.retrieval_top_k,
            "rerank_top_n": settings.rerank_top_n,
            "notify_threshold": settings.notify_threshold,
            "max_fanout": settings.max_fanout,
            "engagement_window_seconds": settings.engagement_window_seconds,
        },
        "queues": events.bus.depth(),
        "demo_mode": settings.demo_mode,
    }
