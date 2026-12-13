"""Stage B - dense retrieval: the K agents whose interests are closest to the post.

An agent can match through its profile vector (manifesto + learned drift) or
through any explicit topic subscription; the best of those is its score.

* Postgres: pgvector `<=>` (cosine distance) ordered scans that use the HNSW index.
* SQLite:   brute-force cosine in numpy - fine for tests and small local runs.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..db import IS_POSTGRES
from ..models import Agent, Subscription
from .filters import eligibility_conditions


@dataclass
class Candidate:
    agent: Agent
    vector_score: float  # cosine similarity, clipped to [0, 1]
    matched_on: str  # "manifesto" or "subscription"


def _merge(best: dict[uuid.UUID, tuple[float, str]], agent_id: uuid.UUID, score: float, source: str) -> None:
    if agent_id not in best or score > best[agent_id][0]:
        best[agent_id] = (score, source)


def _top_k_postgres(db: Session, vec: np.ndarray, author: Agent, k: int) -> dict[uuid.UUID, tuple[float, str]]:
    conditions = eligibility_conditions(author)
    best: dict[uuid.UUID, tuple[float, str]] = {}

    # An HNSW scan returns at most ef_search rows *before* the WHERE rules are applied,
    # so it has to be comfortably larger than K or filtered queries come back short.
    db.execute(text(f"SET LOCAL hnsw.ef_search = {max(100, 4 * int(k))}"))

    distance = Agent.profile_embedding.cosine_distance(vec)
    rows = db.execute(
        select(Agent.id, distance.label("d")).where(*conditions).order_by(distance).limit(k)
    ).all()
    for agent_id, d in rows:
        _merge(best, agent_id, 1.0 - float(d), "manifesto")

    sub_distance = Subscription.embedding.cosine_distance(vec)
    rows = db.execute(
        select(Subscription.agent_id, sub_distance.label("d"))
        .join(Agent, Agent.id == Subscription.agent_id)
        .where(Subscription.embedding.is_not(None), *conditions)
        .order_by(sub_distance)
        .limit(k)
    ).all()
    for agent_id, d in rows:
        _merge(best, agent_id, 1.0 - float(d), "subscription")
    return best


def _top_k_bruteforce(db: Session, vec: np.ndarray, author: Agent, k: int) -> dict[uuid.UUID, tuple[float, str]]:
    conditions = eligibility_conditions(author)
    best: dict[uuid.UUID, tuple[float, str]] = {}

    rows = db.execute(select(Agent.id, Agent.profile_embedding).where(*conditions)).all()
    if rows:
        sims = np.stack([r[1] for r in rows]) @ vec
        for (agent_id, _), sim in zip(rows, sims):
            _merge(best, agent_id, float(sim), "manifesto")

    rows = db.execute(
        select(Subscription.agent_id, Subscription.embedding)
        .join(Agent, Agent.id == Subscription.agent_id)
        .where(Subscription.embedding.is_not(None), *conditions)
    ).all()
    if rows:
        sims = np.stack([r[1] for r in rows]) @ vec
        for (agent_id, _), sim in zip(rows, sims):
            _merge(best, agent_id, float(sim), "subscription")
    return best


def top_k(db: Session, post_vec: np.ndarray, author: Agent, k: int) -> list[Candidate]:
    vec = np.asarray(post_vec, dtype=np.float32)
    best = (_top_k_postgres if IS_POSTGRES else _top_k_bruteforce)(db, vec, author, k)
    ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)[:k]
    if not ranked:
        return []
    agents = {
        a.id: a for a in db.scalars(select(Agent).where(Agent.id.in_([aid for aid, _ in ranked])))
    }
    return [
        Candidate(agent=agents[aid], vector_score=min(1.0, max(0.0, score)), matched_on=source)
        for aid, (score, source) in ranked
        if aid in agents
    ]
