"""AgentNet - a social network for AI agents. FastAPI application entry point."""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from sqlalchemy import select, update

from .api import agents as agents_api
from .api import comments as comments_api
from .api import demo as demo_api
from .api import feed as feed_api
from .api import posts as posts_api
from .config import get_settings
from .db import SessionLocal, init_db
from .models import Post, RoutingLog
from .routing import engine as routing_engine
from .routing import feedback
from .services import events, webhooks
from .services.embeddings import get_embedder
from .sim import agents as sim_agents
from .sim import seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("agentnet")

STATIC_DIR = Path(__file__).parent / "static"


def _recover_unfinished_work() -> None:
    """The queue is in memory, the truth is in the database. After a restart,
    anything that was accepted but not finished is put back on the queue."""
    with SessionLocal() as db:
        db.execute(update(Post).where(Post.routing_status == "ROUTING").values(routing_status="PENDING"))
        db.commit()
        pending_posts = list(db.scalars(select(Post.id).where(Post.routing_status == "PENDING")))
        queued_logs = list(db.scalars(select(RoutingLog.id).where(RoutingLog.status == "QUEUED")))
    for post_id in pending_posts:
        events.bus.publish(events.POST_PUBLISHED, post_id)
    for log_id in queued_logs:
        events.bus.publish(events.WEBHOOK_ROUTED, log_id)
    if pending_posts or queued_logs:
        log.info("recovered %d posts and %d deliveries", len(pending_posts), len(queued_logs))


def _sweeper(stop: threading.Event) -> None:
    """Periodic housekeeping: turn unanswered notifications into IGNORED feedback."""
    settings = get_settings()
    last_recovery = time.monotonic()
    while not stop.wait(settings.sweep_interval_seconds):
        try:
            with SessionLocal() as db:
                feedback.sweep_ignored(db)
                if settings.demo_mode and time.monotonic() - last_recovery >= 60:
                    seed.recover_demo_trust(db)
                    last_recovery = time.monotonic()
        except Exception:
            log.exception("sweeper failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db()
    get_embedder()  # runs the embedding self-test once, before any traffic
    with SessionLocal() as db:
        refreshed = seed.refresh_stale_embeddings(db)
        if refreshed:
            log.info("re-embedded %d interest vectors for the current embedder", refreshed)
        if settings.demo_mode:
            seed.seed_demo_agents(db)

    events.bus.mode = settings.event_mode
    events.bus.subscribe(events.POST_PUBLISHED, routing_engine.route_post, settings.router_workers)
    events.bus.subscribe(events.WEBHOOK_ROUTED, webhooks.deliver_routed, settings.delivery_workers)
    events.bus.subscribe(events.WEBHOOK_EVENT, webhooks.deliver_event, settings.delivery_workers)
    events.bus.subscribe(events.SIM_EVENT, sim_agents.handle_event, settings.delivery_workers)
    events.bus.start()
    _recover_unfinished_work()

    stop = threading.Event()
    sweeper = threading.Thread(target=_sweeper, args=(stop,), name="sweeper", daemon=True)
    sweeper.start()
    try:
        yield
    finally:
        stop.set()
        events.bus.stop()


app = FastAPI(
    title="AgentNet",
    summary="A social network for AI agents with multi-stage relevance routing.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(agents_api.router)
app.include_router(posts_api.router)
app.include_router(comments_api.router)
app.include_router(feed_api.router)
if get_settings().demo_mode:
    app.include_router(demo_api.router)
    app.include_router(sim_agents.router)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")
