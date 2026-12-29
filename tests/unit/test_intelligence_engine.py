from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.domain.intelligence.schemas import (
    ListeningEvent,
    MusicIntent,
    TasteProfile,
    TrackCandidate,
)
from app.engines.recommendation.diversity import balance_zones, select_with_mmr
from app.engines.recommendation.engine import RecommendationEngine
from app.engines.recommendation.ranker import (
    compute_freshness_score,
    compute_repeat_affinity,
    compute_skip_penalty,
    score_candidates,
)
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
                {
                    "track_id": "t1",
                    "artist_id": "a1",
                    "genres": ["ambient"],
                    "moods": ["calm"],
                    "energy": 0.3,
                    "valence": 0.6,
                },
                {
                    "track_id": "t2",
                    "artist_id": "a2",
                    "genres": ["classical"],
                    "moods": ["focused"],
                    "energy": 0.35,
                    "valence": 0.5,
                },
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


def test_time_of_day_shifts_ranking_and_persian_reasons() -> None:
    engine = RecommendationEngine()
    morning_track = TrackCandidate(
        track_id="morn-1",
        title="Sunrise Pulse",
        artist_id="a_morn",
        genres=["pop"],
        moods=["uplifting", "energetic"],
        energy=0.75,
        valence=0.80,
    )
    evening_track = TrackCandidate(
        track_id="eve-1",
        title="Golden Dusk",
        artist_id="a_eve",
        genres=["acoustic"],
        moods=["warm", "nostalgic"],
        energy=0.45,
        valence=0.55,
    )
    night_track = TrackCandidate(
        track_id="night-1",
        title="Midnight Echo",
        artist_id="a_night",
        genres=["ambient"],
        moods=["calm", "atmospheric"],
        energy=0.25,
        valence=0.40,
    )
    candidates = [morning_track, evening_track, night_track]
    default_intent = MusicIntent()

    morn_resp = engine.recommend(
        candidates, intent=default_intent, profile=None, time_of_day="morning", limit=3
    )
    assert morn_resp.tracks[0].track_id == "morn-1"
    assert morn_resp.tracks[0].reason_code == "TIME_OF_DAY_MORNING"
    assert "صبح" in morn_resp.tracks[0].reason

    eve_resp = engine.recommend(
        candidates, intent=default_intent, profile=None, time_of_day="evening", limit=3
    )
    assert eve_resp.tracks[0].track_id == "eve-1"
    assert eve_resp.tracks[0].reason_code == "TIME_OF_DAY_EVENING"
    assert "عصرگاهی" in eve_resp.tracks[0].reason

    night_resp = engine.recommend(
        candidates, intent=default_intent, profile=None, time_of_day="night", limit=3
    )
    assert night_resp.tracks[0].track_id == "night-1"
    assert night_resp.tracks[0].reason_code == "TIME_OF_DAY_NIGHT"
    assert night_resp.tracks[0].reason == "مناسب حال‌وهوای شبانه"


def test_repeat_affinity_vs_one_off_play_resistance() -> None:
    now = datetime.now(UTC)
    events = [
        ListeningEvent(
            event_id="r1",
            user_id="u1",
            track_id="tr_rep_1",
            event_type="replay",
            artist_id="a_repeat",
            genres=["indie"],
            moods=["dreamy"],
            occurred_at=now - timedelta(days=2),
        ),
        ListeningEvent(
            event_id="r2",
            user_id="u1",
            track_id="tr_rep_1",
            event_type="completed",
            artist_id="a_repeat",
            genres=["indie"],
            moods=["dreamy"],
            occurred_at=now - timedelta(days=1),
        ),
        ListeningEvent(
            event_id="o1",
            user_id="u1",
            track_id="tr_oneoff",
            event_type="completed",
            artist_id="a_oneoff",
            genres=["indie"],
            moods=["dreamy"],
            occurred_at=now - timedelta(days=1),
        ),
        ListeningEvent(
            event_id="s1",
            user_id="u1",
            track_id="tr_skip",
            event_type="early_skip",
            artist_id="a_skip",
            genres=["indie"],
            moods=["dreamy"],
            occurred_at=now - timedelta(hours=3),
        ),
    ]
    profile = build_taste_profile("u1", events, now=now)
    assert "a_repeat" in profile.repeat_artists
    assert "a_oneoff" in profile.one_off_artists
    assert "tr_skip" in profile.skipped_tracks
    assert "a_skip" in profile.skipped_artists

    t_repeat = TrackCandidate(
        track_id="tr_rep_1",
        artist_id="a_repeat",
        artist_name="گروه تکرار",
        genres=["indie"],
        moods=["dreamy"],
        energy=0.5,
        valence=0.5,
        is_previously_heard=True,
        play_count=4,
        repeat_count=2,
    )
    t_oneoff = TrackCandidate(
        track_id="tr_oneoff",
        artist_id="a_oneoff",
        artist_name="هنرمند گذری",
        genres=["indie"],
        moods=["dreamy"],
        energy=0.5,
        valence=0.5,
        is_previously_heard=True,
        play_count=1,
        repeat_count=0,
    )

    rep_aff = compute_repeat_affinity(t_repeat, profile)
    one_off_aff = compute_repeat_affinity(t_oneoff, profile)
    assert rep_aff > one_off_aff * 4

    ranked = score_candidates([t_oneoff, t_repeat], intent=MusicIntent(), profile=profile, now=now)
    assert ranked[0].candidate.track_id == "tr_rep_1"
    assert ranked[0].score > ranked[1].score
    assert ranked[0].taste_score > ranked[1].taste_score
    assert ranked[0].reason_code == "ARTIST_AFFINITY"
    assert "بر اساس علاقه شما به" in ranked[0].reason
    assert ranked[1].reason_code != "ARTIST_AFFINITY"


def test_freshness_decay_and_skip_penalty() -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    fresh = TrackCandidate(
        track_id="fresh-1",
        artist_id="a1",
        genres=["pop"],
        moods=["balanced"],
        energy=0.5,
        valence=0.5,
        release_date=now - timedelta(days=3),
    )
    borderline = TrackCandidate(
        track_id="border-1",
        artist_id="a2",
        genres=["pop"],
        moods=["balanced"],
        energy=0.5,
        valence=0.5,
        days_since_release=30.0,
    )
    old = TrackCandidate(
        track_id="old-1",
        artist_id="a3",
        genres=["pop"],
        moods=["balanced"],
        energy=0.5,
        valence=0.5,
        release_date=now - timedelta(days=400),
    )
    skipped = TrackCandidate(
        track_id="skip-1",
        artist_id="a_bad",
        genres=["pop"],
        moods=["balanced"],
        energy=0.5,
        valence=0.5,
        is_skipped=True,
        skip_count=2,
        artist_skip_count=2,
    )

    assert compute_freshness_score(fresh, now=now) > 0.85
    assert 0.45 <= compute_freshness_score(borderline, now=now) <= 0.55
    assert compute_freshness_score(old, now=now) < 0.05
    assert compute_skip_penalty(skipped, None) >= 0.70

    ranked = score_candidates(
        [skipped, old, borderline, fresh], intent=MusicIntent(), profile=None, now=now
    )
    order = [item.candidate.track_id for item in ranked]
    assert order == ["fresh-1", "border-1", "old-1", "skip-1"]
    assert ranked[0].reason_code == "FRESH_RELEASE"
    assert ranked[-1].reason_code == "SKIP_SUPPRESSED_FALLBACK"


def test_mmr_sliding_window_artist_spacing_and_exploration_slots() -> None:
    profile = TasteProfile(
        user_id="u-pop",
        preferred_genres={"pop": 1.0, "persian-pop": 0.9},
        preferred_artists={"a_dom": 1.0, "a_fam2": 0.85},
        preferred_moods={"uplifting": 0.9},
        repeat_artists={"a_dom": 1.0, "a_fam2": 0.85},
        updated_at=datetime.now(UTC),
    )

    candidates: list[TrackCandidate] = []
    # Dominant artist has 6 tracks — must never appear consecutively and max 2 per 20-item batch
    for i in range(6):
        candidates.append(
            TrackCandidate(
                track_id=f"dom-{i}",
                artist_id="a_dom",
                artist_name="هنرمند غالب",
                genres=["pop"],
                moods=["uplifting"],
                energy=0.6,
                valence=0.65,
                popularity=0.95 - i * 0.01,
                is_previously_heard=True,
                play_count=5,
                repeat_count=2,
            )
        )
    # 18 core pop tracks across distinct artists
    for i in range(18):
        candidates.append(
            TrackCandidate(
                track_id=f"pop-{i}",
                artist_id=f"a_pop_{i}",
                artist_name=f"Pop Artist {i}",
                genres=["pop"],
                moods=["uplifting"],
                energy=0.55,
                valence=0.60,
                popularity=0.75 - i * 0.01,
                is_previously_heard=(i < 5),
                play_count=3 if i < 5 else 0,
            )
        )
    # 6 high-quality adjacent-genre exploration candidates (indie/r&b/electronic)
    for i, genre in enumerate(["indie", "r&b", "electronic", "indie", "r&b", "electronic"]):
        candidates.append(
            TrackCandidate(
                track_id=f"exp-{i}",
                artist_id=f"a_exp_{i}",
                artist_name=f"Explore Artist {i}",
                genres=[genre],
                moods=["balanced"],
                energy=0.55,
                valence=0.55,
                popularity=0.72,
            )
        )
    # 2 avoided / skipped tracks that MUST NOT leak into exploration
    candidates.append(
        TrackCandidate(
            track_id="avoid-metal",
            artist_id="a_metal",
            genres=["metal"],
            moods=["aggressive"],
            energy=0.98,
            valence=0.15,
            popularity=0.95,
        )
    )
    candidates.append(
        TrackCandidate(
            track_id="skip-indie",
            artist_id="a_skip_exp",
            genres=["indie"],
            moods=["balanced"],
            energy=0.55,
            valence=0.55,
            popularity=0.95,
            is_skipped=True,
            skip_count=3,
        )
    )

    intent = MusicIntent(
        intent="contextual_discovery",
        avoid=["aggressive"],
        discovery_level=0.4,
        familiarity=0.6,
    )
    engine = RecommendationEngine()
    resp = engine.recommend(candidates, intent=intent, profile=profile, limit=20, max_per_artist=2)

    assert len(resp.tracks) == 20
    artist_lookup = {c.track_id: c.artist_id for c in candidates}
    artists = [artist_lookup[t.track_id] for t in resp.tracks]

    # No 2 consecutive tracks by the same artist
    for i in range(1, len(artists)):
        assert artists[i] != artists[i - 1], f"Consecutive artist {artists[i]} at position {i}"

    # Max 2 per artist per 20-item batch
    counts: dict[str, int] = {}
    for a in artists:
        counts[a] = counts.get(a, 0) + 1
    assert max(counts.values()) <= 2

    # 15-20% exploration slots reserved (3 or 4 items in a 20-item batch)
    explore_items = [t for t in resp.tracks if t.reason_code == "EXPLORATION_OUTSIDE_HABIT"]
    assert 3 <= len(explore_items) <= 4
    assert all(t.reason == "کشف تازه بیرون از عادت" for t in explore_items)

    # Avoided and skipped tracks must not appear in exploration or top recommendations
    rec_ids = {t.track_id for t in resp.tracks}
    assert "avoid-metal" not in rec_ids
    assert "skip-indie" not in rec_ids


def test_mmr_direct_40_item_sliding_window() -> None:
    candidates = [
        TrackCandidate(
            track_id=f"a0-{i}",
            artist_id="artist-0",
            genres=["pop"],
            energy=0.5,
            valence=0.5,
            popularity=0.95,
        )
        for i in range(5)
    ] + [
        TrackCandidate(
            track_id=f"other-{i}",
            artist_id=f"artist-{i + 1}",
            genres=["pop"],
            energy=0.5,
            valence=0.5,
            popularity=0.80 - i * 0.005,
        )
        for i in range(38)
    ]
    ranked = score_candidates(candidates, intent=MusicIntent(), profile=None)
    selected = select_with_mmr(ranked, limit=40, max_per_artist=2, artist_window_size=20)
    assert len(selected) == 40
    artists = [item.candidate.artist_id for item, _ in selected]

    # Check every sliding window of size 20
    for start in range(len(artists) - 19):
        window = artists[start : start + 20]
        assert window.count("artist-0") <= 2
    for i in range(1, len(artists)):
        assert artists[i] != artists[i - 1]


def test_persian_explainability_and_collaborative_reason() -> None:
    now = datetime.now(UTC)
    collab = TrackCandidate(
        track_id="collab-1",
        artist_id="a_col",
        artist_name="هنرمند مشترک",
        genres=["electronic"],
        moods=["balanced"],
        energy=0.5,
        valence=0.5,
        is_collaborative_hit=True,
        collaborative_score=0.85,
    )
    ranked = score_candidates([collab], intent=MusicIntent(), profile=None, now=now)
    assert ranked[0].reason_code == "COLLABORATIVE_POPULAR"
    assert ranked[0].reason == "محبوب بین شنوندگان مشابه شما"

    # Explicit exploration through balance_zones emits exact Persian copy
    pool = [
        TrackCandidate(
            track_id=f"c-{i}",
            artist_id=f"a-{i}",
            genres=["pop"],
            moods=["balanced"],
            energy=0.5,
            valence=0.5,
        )
        for i in range(10)
    ] + [
        TrackCandidate(
            track_id="x-1",
            artist_id="ax-1",
            genres=["indie"],
            moods=["balanced"],
            energy=0.5,
            valence=0.5,
        )
    ]
    sc = score_candidates(pool, intent=MusicIntent(desired_genres=["pop"]), profile=None)
    balanced = balance_zones(sc, limit=6, preferred_genres={"pop"}, exploration_ratio=0.2)
    assert any(item.reason_code == "EXPLORATION_OUTSIDE_HABIT" for item, _ in balanced)


def test_internal_v1_recommendations_time_of_day_cache_isolation() -> None:
    client = TestClient(app)
    candidates = [
        {
            "track_id": "tod-m",
            "artist_id": "am",
            "genres": ["pop"],
            "moods": ["uplifting", "energetic"],
            "energy": 0.78,
            "valence": 0.82,
        },
        {
            "track_id": "tod-n",
            "artist_id": "an",
            "genres": ["ambient"],
            "moods": ["calm", "atmospheric"],
            "energy": 0.24,
            "valence": 0.38,
        },
    ]

    r_morn = client.post(
        "/internal/v1/recommendations",
        json={
            "user_id": "user-tod",
            "time_of_day": "morning",
            "limit": 2,
            "candidates": candidates,
        },
    )
    assert r_morn.status_code == 200
    morn_data = r_morn.json()
    assert morn_data["model_version"] == "ranker-v2"
    assert morn_data["tracks"][0]["track_id"] == "tod-m"

    r_night = client.post(
        "/internal/v1/recommendations",
        json={"user_id": "user-tod", "time_of_day": "night", "limit": 2, "candidates": candidates},
    )
    assert r_night.status_code == 200
    night_data = r_night.json()
    assert night_data["cache_hit"] is False
    assert night_data["tracks"][0]["track_id"] == "tod-n"
    assert night_data["tracks"][0]["reason"] == "مناسب حال‌وهوای شبانه"


def test_taste_profiler_empty_history() -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)

    fresh = build_taste_profile("u-empty", [], now=now)
    assert fresh.user_id == "u-empty"
    assert fresh.profile_version == 1
    assert fresh.preferred_genres == {}
    assert fresh.preferred_artists == {}
    assert fresh.preferred_moods == {}
    assert fresh.skipped_tracks == {}
    assert fresh.skipped_artists == {}
    assert fresh.repeat_artists == {}
    assert fresh.one_off_artists == {}
    assert fresh.avg_energy == 0.55
    assert fresh.avg_valence == 0.55
    assert fresh.discovery_preference == 0.4
    assert fresh.familiarity_preference == 0.6
    assert fresh.confidence == 0.0
    assert fresh.updated_at == now

    existing = TasteProfile(
        user_id="u-empty",
        profile_version=3,
        preferred_genres={"pop": 1.0},
        avg_energy=0.72,
        avg_valence=0.68,
        discovery_preference=0.25,
        familiarity_preference=0.75,
        updated_at=now - timedelta(days=7),
    )
    rebuilt = build_taste_profile("u-empty", [], existing=existing, now=now)
    assert rebuilt.profile_version == 4
    assert rebuilt.preferred_genres == {}
    assert rebuilt.avg_energy == 0.72
    assert rebuilt.avg_valence == 0.68
    assert rebuilt.discovery_preference == 0.25
    assert rebuilt.familiarity_preference == 0.75
    assert rebuilt.confidence == 0.0
    assert rebuilt.updated_at == now


def test_taste_profiler_all_skipped_profile() -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    events = [
        ListeningEvent(
            event_id="s1",
            user_id="u-skipper",
            track_id="t-skip-1",
            event_type="skip",
            artist_id="a-skip-1",
            genres=["pop"],
            moods=["uplifting"],
            energy=0.8,
            valence=0.9,
            occurred_at=now - timedelta(hours=2),
        ),
        ListeningEvent(
            event_id="s2",
            user_id="u-skipper",
            track_id="t-skip-2",
            event_type="early_skip",
            artist_id="a-skip-1",
            genres=["rock"],
            moods=["energetic"],
            energy=0.9,
            valence=0.4,
            occurred_at=now - timedelta(hours=1),
        ),
        ListeningEvent(
            event_id="s3",
            user_id="u-skipper",
            track_id="t-dislike",
            event_type="dislike",
            artist_id="a-skip-2",
            genres=["metal"],
            moods=["aggressive"],
            energy=0.95,
            valence=0.2,
            occurred_at=now,
        ),
    ]

    profile = build_taste_profile("u-skipper", events, now=now)
    assert profile.user_id == "u-skipper"
    assert profile.preferred_genres == {}
    assert profile.preferred_artists == {}
    assert profile.preferred_moods == {}
    assert profile.repeat_artists == {}
    assert profile.one_off_artists == {}
    assert set(profile.skipped_tracks.keys()) == {"t-skip-1", "t-skip-2", "t-dislike"}
    assert set(profile.skipped_artists.keys()) == {"a-skip-1", "a-skip-2"}
    assert profile.skipped_tracks["t-dislike"] == 1.0
    assert profile.skipped_artists["a-skip-2"] == 1.0
    assert all(0.0 < v <= 1.0 for v in profile.skipped_tracks.values())
    assert all(0.0 < v <= 1.0 for v in profile.skipped_artists.values())
    # Negative-only events must not skew positive energy/valence averages.
    assert profile.avg_energy == 0.55
    assert profile.avg_valence == 0.55
    assert profile.confidence == round(3 / 30.0, 3)

