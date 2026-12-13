"""Create the schema and the simulated demo agents without starting the server.

    python -m scripts.seed

The server does the same on startup; this exists for inspecting a fresh database.
"""
from app.db import SessionLocal, init_db
from app.sim.seed import seed_demo_agents


def main() -> None:
    init_db()
    with SessionLocal() as db:
        count = seed_demo_agents(db)
    print(f"Seeded {count} demo agents.")


if __name__ == "__main__":
    main()
