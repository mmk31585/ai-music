from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.domain.intelligence.schemas import (
    ListeningEvent,
    MusicIntent,
    TrackCandidate,
)
from app.engines.recommendation.engine import RecommendationEngine
from app.engines.taste.profiler import build_taste_profile
from app.main import app
from app.providers.llm.router import HeuristicFallbackParser


@pytest.mark.asyncio
async def test_heuristic_intent_parser_persian_and_english() -> None:
    parser = HeuristicFallbackParser()

    fa_intent = await parser.parse_intent(
        "بعد از کار خسته‌ام، غمگین نباشه و تکراری نباشه، یه چیزی برای رانندگی شبانه",
        language="fa",
    )
    assert fa_intent.activity == "night_driving"
    assert "very_sad" in fa_intent.avoid
    assert "recently_played" in fa_intent.avoid
    assert fa_intent.discovery_level >= 0.75
    assert fa_intent.source == "heuristic_fallback"

    en_intent = await parser.parse_intent(
        "I want calm instrumental music for studying, no vocals",
        language="en",
    )
    assert en_intent.activity == "studying"
    assert en_intent.intent == "focus"
    assert "vocals" in en_intent.avoid


def test_taste_profiler_exponential_decay() -> None:
    now = datetime.now(UTC)
    events = [
        ListeningEvent(
            event_id="e1",
            user_id="u1",
            track_id="t1",
            event_type="like",
            artist_id="a_recent",
            genres=["indie"],
            moods=["dreamy"],
            energy=0.6,
            valence=0.7,
            occurred_at=now - timedelta(days=1),
        ),
        ListeningEvent(
            event_id="e2",
            user_id="u1",
            track_id="t2",
            event_type="like",
            artist_id="a_old",
            genres=["rock"],
            moods=["energetic"],
            energy=0.9,
            valence=0.5,
            occurred_at=now - timedelta(days=180),
        ),
    ]
    profile = build_taste_profile("u1", events, now=now)
    assert profile.preferred_artists["a_recent"] > profile.preferred_artists["a_old"]
    assert profile.preferred_genres["indie"] == 1.0
    assert profile.confidence > 0


def test_recommendation_engine_mmr_and_constraints() -> None:
    engine = RecommendationEngine()
    candidates = [
        TrackCandidate(
            track_id=f"calm-{i}",
            title=f"Calm {i}",
            artist_id="a1" if i < 4 else f"a{i}",
            genres=["ambient", "electronic"],
            moods=["calm", "atmospheric"],
            energy=0.35,
            valence=0.55,
            is_previously_heard=(i == 0),
        )
        for i in range(6)
    ] + [
        TrackCandidate(
            track_id="sad-1",
            title="Very Sad",
            artist_id="a_sad",
            genres=["ambient"],
            moods=["melancholic"],
            energy=0.25,
            valence=0.10,
        ),
        TrackCandidate(
            track_id="heavy-1",
            title="Very Aggressive",
            artist_id="a_heavy",
            genres=["metal"],
            moods=["aggressive"],
            energy=0.95,
            valence=0.20,
        ),
    ]

    intent = MusicIntent(
        intent="emotional_reset",
        mood=["calm", "atmospheric"],
        avoid=["very_sad", "aggressive"],
        discovery_level=0.6,
        familiarity=0.4,
    )
    resp = engine.recommend(candidates, intent=intent, profile=None, limit=5, max_per_artist=2)
    assert len(resp.tracks) == 5

    # Artist cap respected
    artist_lookup = {c.track_id: c.artist_id for c in candidates}
    a1_count = sum(1 for item in resp.tracks if artist_lookup[item.track_id] == "a1")
    assert a1_count <= 2

    # Negative constraints pushed sad/aggressive tracks to the bottom / out of top picks
    top_ids = {item.track_id for item in resp.tracks[:3]}
    assert "sad-1" not in top_ids
    assert "heavy-1" not in top_ids


def test_internal_v1_context_and_recommendations_endpoints() -> None:
    client = TestClient(app)

    health = client.get("/internal/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["schema"] == "intelligence"

    ctx_resp = client.post(
        "/internal/v1/context/parse",
        json={
            "user_id": "user-1",
            "session_id": "sess-1",
            "message": "یه موسیقی آرام برای تمرکز",
            "language": "fa",
        },
    )
    assert ctx_resp.status_code == 200
    ctx = ctx_resp.json()
    assert ctx["intent"] == "focus"
    assert ctx["context_id"]

    rec_resp = client.post(
        "/internal/v1/recommendations",
        json={
            "user_id": "user-1",
            "session_id": "sess-1",
            "context_id": ctx["context_id"],
            "limit": 2,
            "candidates": [
                {"track_id": "t1", "artist_id": "a1", "genres": ["ambient"], "moods": ["calm"], "energy": 0.3, "valence": 0.6},
                {"track_id": "t2", "artist_id": "a2", "genres": ["classical"], "moods": ["focused"], "energy": 0.35, "valence": 0.5},
            ],
        },
    )
    assert rec_resp.status_code == 200
    data = rec_resp.json()
    assert len(data["tracks"]) == 2
    assert data["context_id"] == ctx["context_id"]

    fb_resp = client.post(
        "/internal/v1/feedback",
        json={
            "user_id": "user-1",
            "recommendation_id": data["recommendation_id"],
            "context_id": ctx["context_id"],
            "track_id": "t1",
            "feedback_type": "too_slow",
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["context_updated"] is True
    assert fb_resp.json()["taste_updated"] is False
