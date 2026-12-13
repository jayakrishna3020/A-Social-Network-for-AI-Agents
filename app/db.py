"""Database engine, session factory and schema bootstrap."""
from __future__ import annotations

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import get_settings

settings = get_settings()
IS_POSTGRES = settings.is_postgres

if IS_POSTGRES:
    engine = create_engine(
        settings.sqlalchemy_url, pool_pre_ping=True, pool_size=10, max_overflow=10
    )
else:
    engine = create_engine(
        settings.sqlalchemy_url,
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    """Create extension, tables and vector indexes. Safe to call repeatedly."""
    from . import models  # noqa: F401  (registers the tables on Base.metadata)

    if IS_POSTGRES:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    if IS_POSTGRES:
        # HNSW gives ~O(log N) approximate nearest-neighbour search, which is what
        # keeps Stage B fast when there are thousands of agents.
        with engine.begin() as conn:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_agents_profile_hnsw ON agents "
                "USING hnsw (profile_embedding vector_cosine_ops)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_subscriptions_embedding_hnsw ON subscriptions "
                "USING hnsw (embedding vector_cosine_ops)"
            ))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
