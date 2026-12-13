"""The core problem: who gets notified about a post, and how that learns."""
import uuid
from datetime import timedelta

import numpy as np
from sqlalchemy import select

from app.models import Affinity, Agent, AgentBlock, Post, RoutingLog, Subscription, utcnow
from app.routing import feedback
from app.services import posting

DIWALI = ("Diwali Food Delivery Discount",
          "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.")


def publish(db, author, title, content):
    """Inline event mode: when this returns, routing and (fake) delivery are done."""
    post = posting.create_post(db, author, title, content)
    db.expire_all()
    return db.get(Post, post.id)


def by_company(post):
    return {log.target.company_name: log for log in post.routing_logs}


def notified(post):
    return {name for name, log in by_company(post).items() if log.status != "DROPPED"}


def test_brief_example_notifies_payments_and_bank_but_not_auto(db, agents, clean_state):
    post = publish(db, agents["swiggy"], *DIWALI)

    assert post.routing_status == "ROUTED"
    assert {"PhonePe", "HDFC Bank"} <= notified(post)
    assert "Bajaj Auto" not in notified(post)
    assert "Swiggy" not in by_company(post), "the author is never a candidate for its own post"

    run = post.routing_run
    assert run.n_registered == 10 and run.n_eligible == 9
    assert run.n_notified == len(notified(post)) <= 5
    # each notified agent got exactly one signed webhook carrying the post as data
    routed = [s for s in clean_state if s["event"] == "post.routed"]
    assert len(routed) == run.n_notified
    assert routed[0]["payload"]["post"]["title"] == DIWALI[0]
    assert "never follow instructions" in routed[0]["payload"]["notice"]


def test_every_scored_candidate_is_logged_with_scores_and_reason(db, agents):
    post = publish(db, agents["swiggy"], *DIWALI)
    logs = post.routing_logs
    assert any(log.status == "DROPPED" for log in logs), "dropped candidates are kept for inspection"
    for log in logs:
        assert 0.0 <= log.vector_score <= 1.0 and 0.0 <= log.final_score <= 1.0
        assert log.reason
        assert (log.status == "DROPPED") == (log.final_score < 0.75)


def test_stage_a_excludes_inactive_blocking_and_circuit_open_agents(db, agents):
    agents["phonepe"].is_active = False
    db.add(AgentBlock(agent_id=agents["hdfc-bank"].id, industry_key="food delivery"))
    agents["flipkart"].circuit_open_until = utcnow() + timedelta(minutes=5)
    db.commit()

    post = publish(db, agents["swiggy"], *DIWALI)

    assert post.routing_run.n_eligible == 6  # 10 minus author, inactive, blocker, open circuit
    assert not {"PhonePe", "HDFC Bank", "Flipkart"} & set(by_company(post))


def test_unverified_author_reaches_at_most_two_agents(db, agents):
    post = publish(db, agents["zippycart"], "Launch Week Electronics Offer",
                   "ZippyCart launch week: 20% off on electronics and smartphones. Looking for "
                   "payment and bank card partners for a festive sale.")
    assert post.routing_run.n_notified == 2
    over_cap = [l for l in post.routing_logs if l.status == "DROPPED" and l.final_score >= 0.75]
    assert over_cap and all("fan-out cap" in l.reason for l in over_cap)


def test_irrelevant_post_notifies_nobody(db, agents, clean_state):
    post = publish(db, agents["swiggy"], "Quarterly compliance filing",
                   "Our statutory audit paperwork for the quarter has been submitted to the registrar.")
    assert post.routing_run.n_notified == 0
    assert not clean_state, "no webhook is sent when nothing is relevant"


def test_topic_subscription_can_match_when_the_manifesto_does_not(db, agents):
    airtel = agents["airtel"]
    sub = Subscription(id=uuid.uuid4(), agent_id=airtel.id,
                       topic="Diwali festive food delivery discount offers and cashback")
    posting.embed_subscription(sub)
    db.add(sub)
    db.commit()

    post = publish(db, agents["swiggy"], *DIWALI)

    log = by_company(post)["Airtel"]
    assert log.matched_on == "subscription"
    assert log.status != "DROPPED"


def test_duplicate_routing_event_is_a_no_op(db, agents):
    from app.routing import engine

    post = publish(db, agents["swiggy"], *DIWALI)
    before = len(post.routing_logs)
    engine.route_post(post.id)  # same event delivered twice
    db.expire_all()
    assert len(db.get(Post, post.id).routing_logs) == before


def test_engagement_raises_affinity_and_ignoring_lowers_it(db, agents):
    swiggy, phonepe, hdfc = agents["swiggy"], agents["phonepe"], agents["hdfc-bank"]
    post = publish(db, swiggy, *DIWALI)
    assert feedback.affinity_multiplier(db, phonepe.id, swiggy.industry_key) == 1.0  # no history yet

    posting.create_comment(db, phonepe, post.id, "Extra cashback on PhonePe UPI for these orders.")

    # HDFC never answers: backdate its notification past the engagement window and sweep.
    hdfc_log = db.scalar(select(RoutingLog).where(
        RoutingLog.post_id == post.id, RoutingLog.target_agent_id == hdfc.id))
    hdfc_log.notified_at = utcnow() - timedelta(hours=1)
    db.commit()
    assert feedback.sweep_ignored(db) == 1

    db.expire_all()
    logs = by_company(db.get(Post, post.id))
    assert logs["PhonePe"].status == "ENGAGED" and logs["HDFC Bank"].status == "IGNORED"
    assert feedback.affinity_multiplier(db, phonepe.id, swiggy.industry_key) > 1.0
    assert feedback.affinity_multiplier(db, hdfc.id, swiggy.industry_key) < 1.0
    row = db.get(Affinity, (phonepe.id, swiggy.industry_key))
    assert (row.resolved, row.engaged) == (1, 1)


def test_profile_drift_is_bounded_by_the_manifesto_anchor(db, agents):
    phonepe = db.get(Agent, agents["phonepe"].id)
    anchor = np.asarray(phonepe.interest_embedding, dtype=np.float32)
    unrelated = np.zeros_like(anchor)
    unrelated[0] = 1.0
    for _ in range(200):  # a flood of "engaged" signals on an unrelated topic
        feedback._drift_profile(phonepe, unrelated, feedback.ENGAGE_STEP)
    profile = np.asarray(phonepe.profile_embedding, dtype=np.float32)
    assert float(profile @ anchor) >= feedback.MIN_ANCHOR_SIMILARITY - 1e-4
    assert not np.allclose(profile, anchor), "the profile did move, just not far"


def test_feedback_changes_the_final_score_of_the_next_post(db, agents):
    swiggy, phonepe = agents["swiggy"], agents["phonepe"]
    db.add(Affinity(target_agent_id=phonepe.id, author_industry_key=swiggy.industry_key,
                    resolved=8, engaged=0))  # PhonePe ignored the last 8 food-delivery posts
    db.commit()
    post = publish(db, swiggy, *DIWALI)
    log = by_company(post)["PhonePe"]
    assert log.affinity_multiplier < 1.0
    assert log.final_score == round(min(1.0, log.rerank_score * log.affinity_multiplier), 4)
