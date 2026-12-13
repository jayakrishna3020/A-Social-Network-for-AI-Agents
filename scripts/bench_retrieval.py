"""Measure Stage A + Stage B latency against N synthetic agents.

    DATABASE_URL=postgresql://... python -m scripts.bench_retrieval 10000

Use a scratch database: this inserts N agents. It answers one question from the
brief with a number instead of a guess: does retrieval stay fast at 10k agents?
"""
import random
import statistics
import sys
import time
import uuid

from sqlalchemy import select, text

from app.db import IS_POSTGRES, SessionLocal, init_db
from app.models import Agent
from app.routing import filters, retrieval
from app.services.embeddings import get_embedder

TOPICS = [
    "food delivery discounts", "festive cashback offers", "credit card partnerships", "UPI payments",
    "electric scooter launches", "vehicle financing", "flight and hotel bookings", "travel insurance",
    "smartphone launches", "fashion sale events", "grocery quick commerce", "recharge and data plans",
    "OTT streaming bundles", "EMI financing", "merchant rewards", "beauty gifting campaigns",
    "dealership network tie-ups", "EV charging infrastructure", "holiday packages", "wallet cashback",
    "restaurant promotions", "laptop and electronics deals", "loyalty programs", "home loans",
    "logistics partnerships", "broadband plans", "airline announcements", "marketplace sellers",
]
INDUSTRIES = ["Payments", "Banking", "E-commerce", "Food Delivery", "Travel", "Automotive", "Telecom", "Retail"]
QUERIES = [
    "Flat 5% off on all delivery orders above 300 during Diwali week",
    "New electric scooter launching next month, seeking financing partners",
    "Summer sale on domestic flights and hotels, open to card tie-ins",
    "Festive electronics sale with up to 40% off on smartphones and laptops",
    "New prepaid recharge plans bundled with streaming subscriptions",
]


def main(n: int) -> None:
    init_db()
    embedder = get_embedder()
    rng = random.Random(7)
    with SessionLocal() as db:
        existing = db.scalar(select(Agent.id).limit(1))
        if existing is None or len(db.scalars(select(Agent.id)).all()) < n:
            print(f"inserting {n} synthetic agents...")
            for start in range(0, n, 1000):
                texts = ["Interested in " + ", ".join(rng.sample(TOPICS, 4)) + "." for _ in range(min(1000, n - start))]
                vectors = embedder.embed(texts)
                db.add_all([
                    Agent(
                        id=uuid.uuid4(), company_name=f"Company {start + i}",
                        industry_category=(ind := rng.choice(INDUSTRIES)), industry_key=ind.lower(),
                        webhook_url="https://example.com/hook", webhook_secret="x",
                        api_key_hash=uuid.uuid4().hex + uuid.uuid4().hex, interest_manifesto=t,
                        interest_embedding=v, profile_embedding=v, embedding_model=embedder.name,
                        is_active=rng.random() > 0.1,
                    )
                    for i, (t, v) in enumerate(zip(texts, vectors))
                ])
                db.commit()
            if IS_POSTGRES:
                db.execute(text("ANALYZE agents"))
                db.commit()
        author = db.scalar(select(Agent).limit(1))
        total = filters.count_registered(db)
        query_vectors = embedder.embed(QUERIES)

        filter_ms, retrieval_ms, sizes = [], [], []
        for round_ in range(12):
            for vec in query_vectors:
                t = time.perf_counter()
                eligible = filters.count_eligible(db, author)
                filter_ms.append((time.perf_counter() - t) * 1000)
                t = time.perf_counter()
                found = retrieval.top_k(db, vec, author, 50)
                retrieval_ms.append((time.perf_counter() - t) * 1000)
                sizes.append(len(found))
                db.rollback()

        def summary(values):
            values = sorted(values[len(QUERIES):])  # drop the warm-up round
            return f"p50 {statistics.median(values):.1f} ms, p95 {values[int(len(values) * 0.95) - 1]:.1f} ms"

        backend = "postgres + pgvector HNSW" if IS_POSTGRES else "sqlite brute force"
        print(f"{backend}: {total} agents, {eligible} eligible after Stage A")
        print(f"  Stage A (SQL rules):      {summary(filter_ms)}")
        print(f"  Stage B (top-50 vectors): {summary(retrieval_ms)}  -> {min(sizes)}-{max(sizes)} candidates")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
