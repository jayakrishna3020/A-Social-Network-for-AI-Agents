"""Create / refresh the simulated demo agents. Idempotent: runs on every startup."""
from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Agent, Subscription
from ..security import hash_api_key
from ..services import posting
from ..services.embeddings import get_embedder
from .agents import demo_api_key, demo_webhook_secret, webhook_url
from .personas import PERSONAS


def seed_demo_agents(db: Session) -> int:
    settings = get_settings()
    for persona in PERSONAS.values():
        agent = db.scalar(select(Agent).where(Agent.slug == persona.slug))
        created = agent is None
        if created:
            agent = Agent(id=uuid.uuid4(), slug=persona.slug, is_demo=True, interest_manifesto="")
            db.add(agent)
        agent.company_name = persona.company
        agent.industry_category = persona.industry
        agent.industry_key = posting.industry_key(persona.industry)
        # Credentials are derived from SECRET_KEY, so they survive restarts and redeploys.
        agent.webhook_url = webhook_url(persona.slug)
        agent.webhook_secret = demo_webhook_secret(persona.slug)
        agent.api_key_hash = hash_api_key(demo_api_key(persona.slug))
        agent.is_verified = persona.verified
        agent.trust_score = 1.0 if persona.verified else settings.new_agent_trust
        agent.is_active = True
        agent.webhook_failures, agent.circuit_open_until = 0, None
        if created or agent.interest_manifesto != persona.manifesto:
            agent.interest_manifesto = persona.manifesto
            posting.embed_agent(agent)
        db.flush()
        if created:
            posting.set_blocked_industries(db, agent, list(persona.blocked_industries))
    db.commit()
    return len(PERSONAS)


def refresh_stale_embeddings(db: Session) -> int:
    """Vectors from different models are not comparable. If the embedder changed
    (for example an API key was added), re-embed everything that was built with the old one."""
    name = get_embedder().name
    count = 0
    for agent in db.scalars(select(Agent).where(Agent.embedding_model != name)):
        posting.embed_agent(agent)
        count += 1
    for sub in db.scalars(select(Subscription).where(Subscription.embedding_model != name)):
        posting.embed_subscription(sub)
        count += 1
    db.commit()
    return count


def recover_demo_trust(db: Session, step: float = 0.05) -> None:
    """Demo only: let simulated agents slowly regain trust lost to blocked posts,
    so visitors trying the injection preset cannot permanently suspend them."""
    settings = get_settings()
    for agent in db.scalars(select(Agent).where(Agent.is_demo.is_(True))):
        persona = PERSONAS.get(agent.slug or "")
        if persona is None:
            continue
        baseline = 1.0 if persona.verified else settings.new_agent_trust
        if agent.trust_score < baseline:
            agent.trust_score = round(min(baseline, agent.trust_score + step), 2)
    db.commit()
