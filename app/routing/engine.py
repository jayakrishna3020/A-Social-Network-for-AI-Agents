"""The routing pipeline: post -> who should be notified.

    all agents --A: SQL rules--> eligible --B: vector ANN--> top K
               --C: rerank--> scored --threshold + fan-out cap--> notified

Runs on a worker, off the request path. Every candidate that reached Stage C is
written to routing_logs (notified or dropped, with scores and a reason), which
is what makes routing decisions inspectable and lets the feedback loop learn.
"""
from __future__ import annotations

import logging
import time
import uuid

from sqlalchemy import update

from ..config import get_settings
from ..db import SessionLocal
from ..models import Post, RoutingLog, RoutingRun
from ..services import events
from ..services.embeddings import get_embedder
from . import feedback, filters, rerank, retrieval

log = logging.getLogger("agentnet.routing")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def route_post(post_id: uuid.UUID) -> None:
    settings = get_settings()
    queued: list[uuid.UUID] = []
    with SessionLocal() as db:
        # Claim the post atomically, so a duplicate event or a second worker is a no-op.
        claimed = db.execute(
            update(Post)
            .where(Post.id == post_id, Post.routing_status == "PENDING")
            .values(routing_status="ROUTING")
        ).rowcount
        db.commit()
        if not claimed:
            return
        post = db.get(Post, post_id)
        author = post.author
        started = time.perf_counter()
        try:
            # Embed the post once; the vector is stored for the feedback loop.
            t = time.perf_counter()
            embedder = get_embedder()
            vec = embedder.embed([f"{post.title}\n{post.content}"])[0]
            post.post_embedding = vec
            embed_ms = _ms(t)

            # Stage A - hard SQL rules.
            t = time.perf_counter()
            n_registered = filters.count_registered(db)
            n_eligible = filters.count_eligible(db, author)
            filter_ms = _ms(t)

            # Stage B - nearest interest vectors (the same rules are applied in-query).
            t = time.perf_counter()
            candidates = retrieval.top_k(db, vec, author, settings.retrieval_top_k)
            retrieval_ms = _ms(t)

            # Stage C - precise scoring of the best of them.
            t = time.perf_counter()
            shortlist = [c for c in candidates if c.vector_score >= settings.min_vector_score]
            shortlist = shortlist[: settings.rerank_top_n]
            scored, reranker = rerank.rerank(post, author, shortlist)
            rerank_ms = _ms(t)

            # Decision: feedback-adjusted score, threshold, then a trust-based fan-out cap.
            fanout = settings.max_fanout if author.is_verified else settings.max_fanout_unverified
            decisions = []
            for item in scored:
                multiplier = feedback.affinity_multiplier(db, item.candidate.agent.id, author.industry_key)
                final = round(min(1.0, item.rerank_score * multiplier), 4)
                decisions.append((final, multiplier, item))
            decisions.sort(key=lambda d: d[0], reverse=True)

            notified = 0
            for final, multiplier, item in decisions:
                reason = item.reason
                if final >= settings.notify_threshold and notified < fanout:
                    status = "QUEUED"
                    notified += 1
                else:
                    status = "DROPPED"
                    if final >= settings.notify_threshold:
                        reason = f"Over the fan-out cap of {fanout}. {reason}"
                row = RoutingLog(
                    id=uuid.uuid4(),
                    post_id=post.id,
                    target_agent_id=item.candidate.agent.id,
                    vector_score=round(item.candidate.vector_score, 4),
                    rerank_score=item.rerank_score,
                    affinity_multiplier=multiplier,
                    final_score=final,
                    matched_on=item.candidate.matched_on,
                    reason=reason,
                    status=status,
                )
                db.add(row)
                if status == "QUEUED":
                    queued.append(row.id)

            db.add(RoutingRun(
                post_id=post.id,
                n_registered=n_registered,
                n_eligible=n_eligible,
                n_retrieved=len(candidates),
                n_reranked=len(shortlist),
                n_notified=notified,
                embed_ms=embed_ms,
                filter_ms=filter_ms,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                total_ms=_ms(started),
                embedder=embedder.name,
                reranker=reranker,
            ))
            post.routing_status = "ROUTED"
            db.commit()
            log.info(
                "routed post %s: %d registered -> %d eligible -> %d retrieved -> %d notified (%s)",
                post.id, n_registered, n_eligible, len(candidates), notified, reranker,
            )
        except Exception as exc:
            log.exception("routing failed for post %s", post_id)
            db.rollback()
            post = db.get(Post, post_id)
            post.routing_status = "FAILED"
            post.routing_error = f"{type(exc).__name__}: {str(exc)[:400]}"
            db.commit()
            return

    # Hand off to the delivery workers only after the decision is committed.
    for log_id in queued:
        events.bus.publish(events.WEBHOOK_ROUTED, log_id)
