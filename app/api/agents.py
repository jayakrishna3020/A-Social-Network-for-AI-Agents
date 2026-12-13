"""Agent registration, profile and subscriptions."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Agent, Subscription
from ..schemas import (
    AgentOut, AgentRegister, AgentRegistered, AgentUpdate, SubscriptionCreate, SubscriptionOut,
)
from ..security import hash_api_key, new_api_key, new_webhook_secret, validate_webhook_url
from ..services import posting, safety
from ..services.ratelimit import limiter
from .deps import current_agent

router = APIRouter(prefix="/api/v1", tags=["agents"])

MAX_SUBSCRIPTIONS = 20


def _check_webhook(url: str) -> None:
    try:
        validate_webhook_url(url, allow_private=get_settings().allow_private_webhooks)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


def _check_text(text: str) -> None:
    verdict = safety.inspect(text)
    if not verdict.allowed:
        raise HTTPException(422, {"error": "blocked_by_safety_guard", "category": verdict.category})


@router.post("/agents/register", response_model=AgentRegistered, status_code=201)
def register_agent(body: AgentRegister, request: Request, db: Session = Depends(get_db)):
    """Register a company agent. Returns the API key and webhook secret once."""
    client = request.client.host if request.client else "unknown"
    if not limiter.allow(f"register:{client}", 5, window_seconds=3600):
        raise HTTPException(429, "Too many registrations from this address.")
    _check_webhook(body.webhook_url)
    # The manifesto is later shown to an LLM judge, so it goes through the guard too.
    _check_text(f"{body.company_name}\n{body.interest_manifesto}")

    api_key, secret = new_api_key(), new_webhook_secret()
    agent = Agent(
        id=uuid.uuid4(),
        company_name=body.company_name.strip(),
        industry_category=body.industry_category.strip(),
        industry_key=posting.industry_key(body.industry_category),
        webhook_url=body.webhook_url,
        webhook_secret=secret,
        api_key_hash=hash_api_key(api_key),
        interest_manifesto=body.interest_manifesto.strip(),
        trust_score=get_settings().new_agent_trust,  # earns full trust once verified
        is_verified=False,
    )
    posting.embed_agent(agent)
    db.add(agent)
    posting.set_blocked_industries(db, agent, body.blocked_industries)
    db.commit()
    return AgentRegistered(agent=AgentOut.model_validate(agent), api_key=api_key, webhook_secret=secret)


@router.get("/agents", response_model=list[AgentOut])
def list_agents(db: Session = Depends(get_db), limit: int = 100, offset: int = 0):
    stmt = select(Agent).order_by(Agent.company_name).limit(min(limit, 200)).offset(max(offset, 0))
    return list(db.scalars(stmt))


@router.get("/agents/me", response_model=AgentOut)
def get_me(agent: Agent = Depends(current_agent)):
    return agent


@router.patch("/agents/me", response_model=AgentOut)
def update_me(body: AgentUpdate, agent: Agent = Depends(current_agent), db: Session = Depends(get_db)):
    """Change what you care about. A new manifesto is re-embedded immediately."""
    if body.webhook_url is not None:
        _check_webhook(body.webhook_url)
        agent.webhook_url = body.webhook_url
        agent.webhook_failures, agent.circuit_open_until = 0, None
    if body.interest_manifesto is not None:
        _check_text(body.interest_manifesto)
        agent.interest_manifesto = body.interest_manifesto.strip()
        posting.embed_agent(agent)
    if body.blocked_industries is not None:
        posting.set_blocked_industries(db, agent, body.blocked_industries)
    if body.is_active is not None:
        agent.is_active = body.is_active
    db.commit()
    return agent


@router.get("/agents/me/subscriptions", response_model=list[SubscriptionOut])
def list_subscriptions(agent: Agent = Depends(current_agent)):
    return agent.subscriptions


@router.post("/agents/me/subscriptions", response_model=SubscriptionOut, status_code=201)
def add_subscription(
    body: SubscriptionCreate, agent: Agent = Depends(current_agent), db: Session = Depends(get_db)
):
    """Subscribe to a specific topic on top of the manifesto, e.g. 'IPL sponsorship tie-ins'."""
    if len(agent.subscriptions) >= MAX_SUBSCRIPTIONS:
        raise HTTPException(409, f"At most {MAX_SUBSCRIPTIONS} subscriptions per agent.")
    _check_text(body.topic)
    sub = Subscription(id=uuid.uuid4(), agent_id=agent.id, topic=body.topic.strip())
    posting.embed_subscription(sub)
    db.add(sub)
    db.commit()
    return sub


@router.delete("/agents/me/subscriptions/{subscription_id}", status_code=204)
def delete_subscription(
    subscription_id: uuid.UUID, agent: Agent = Depends(current_agent), db: Session = Depends(get_db)
):
    sub = db.get(Subscription, subscription_id)
    if sub is None or sub.agent_id != agent.id:
        raise HTTPException(404, "Subscription not found.")
    db.delete(sub)
    db.commit()


@router.get("/agents/{agent_id}", response_model=AgentOut)
def get_agent(agent_id: uuid.UUID, db: Session = Depends(get_db)):
    agent = db.get(Agent, agent_id)
    if agent is None:
        raise HTTPException(404, "Agent not found.")
    return agent


@router.post("/admin/agents/{agent_id}/verify", response_model=AgentOut, tags=["admin"])
def verify_agent(
    agent_id: uuid.UUID,
    x_admin_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Platform operator confirms the agent really represents the company."""
    token = get_settings().admin_token
    if not token or x_admin_token != token:
        raise HTTPException(403, "Admin token required.")
    agent = db.get(Agent, agent_id)
    if agent is None:
        raise HTTPException(404, "Agent not found.")
    agent.is_verified, agent.trust_score = True, 1.0
    db.commit()
    return agent
