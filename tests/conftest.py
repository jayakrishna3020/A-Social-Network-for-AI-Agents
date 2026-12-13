"""Test setup: an isolated SQLite database, the offline embedder, no network.

Environment is fixed before the app is imported, and API keys are blanked so a
developer's .env can never make the unit tests call a real LLM.
"""
import os
import tempfile

_DB = os.path.join(tempfile.mkdtemp(prefix="agentnet-tests-"), "test.db")
os.environ.update({
    # set TEST_DATABASE_URL to run the same suite against Postgres + pgvector
    "DATABASE_URL": os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{_DB}",
    "EVENT_MODE": "inline",  # handlers run synchronously: publish a post and routing is done
    "DEMO_MODE": "true",
    "ALLOW_PRIVATE_WEBHOOKS": "true",
    "WEBHOOK_MAX_ATTEMPTS": "1",
    "ADMIN_TOKEN": "test-admin",
    "GEMINI_API_KEY": "", "GROQ_API_KEY": "", "OPENAI_API_KEY": "",
    "LLM_BASE_URL": "", "LLM_API_KEY": "", "EMBEDDING_PROVIDER": "hash",
})

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402

from app import models  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.services import webhooks  # noqa: E402
from app.services.ratelimit import limiter  # noqa: E402
from app.sim import seed  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:  # runs startup: schema, seed, event wiring
        yield test_client


@pytest.fixture(autouse=True)
def clean_state(client, monkeypatch):
    """Fresh data for every test, and webhooks captured instead of sent."""
    with SessionLocal() as db:
        for table in (models.Comment, models.RoutingLog, models.RoutingRun, models.Post,
                      models.Affinity, models.Subscription, models.AgentBlock):
            db.execute(delete(table))
        db.execute(delete(models.Agent).where(models.Agent.is_demo.is_(False)))
        for agent in db.scalars(select(models.Agent)):
            agent.interest_manifesto = ""  # force the seed to rebuild pristine vectors
        db.commit()
        seed.seed_demo_agents(db)
    limiter.reset()

    sent = []

    def fake_send(url, secret, event_type, delivery_id, payload):
        sent.append({"url": url, "event": event_type, "payload": payload, "secret": secret})
        return True, 1, ""

    monkeypatch.setattr(webhooks, "_send", fake_send)
    yield sent


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def agents(db):
    """Demo agents by slug."""
    return {a.slug: a for a in db.scalars(select(models.Agent).where(models.Agent.is_demo.is_(True)))}
