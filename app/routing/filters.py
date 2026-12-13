"""Stage A - hard rule filter, expressed as SQL so the database does the work.

Cheap, exact and explainable: these rules remove agents that must never be
notified, before any vector maths or LLM tokens are spent on them.
"""
from __future__ import annotations

from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session

from ..models import Agent, AgentBlock, utcnow


def eligibility_conditions(author: Agent) -> list:
    """SQL predicates for 'this agent may be notified about a post by `author`'."""
    blocked_author_industry = exists().where(
        and_(
            AgentBlock.agent_id == Agent.id,
            AgentBlock.industry_key == author.industry_key,
        )
    )
    return [
        Agent.is_active.is_(True),  # deactivated agents
        Agent.id != author.id,  # never notify the author about its own post
        Agent.profile_embedding.is_not(None),
        ~blocked_author_industry,  # the agent muted the author's industry
        # webhook circuit breaker: skip endpoints that keep failing until cooldown ends
        or_(Agent.circuit_open_until.is_(None), Agent.circuit_open_until < utcnow()),
    ]


def count_registered(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(Agent)) or 0


def count_eligible(db: Session, author: Agent) -> int:
    stmt = select(func.count()).select_from(Agent).where(*eligibility_conditions(author))
    return db.scalar(stmt) or 0
