"""Unit tests for cold-start radio continuation & smart playlist completion without embeddings."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.domain.intelligence.schemas import MusicIntent, TrackCandidate
from app.engines.recommendation.continuation import (
    canonicalize_genre,
    compute_track_to_track_similarity,
    genre_affinity,
    rank_metadata_candidates,
    tempo_similarity,
)
from app.engines.recommendation.engine import RecommendationEngine
from app.main import app


def test_canonical_and_adjacent_genre_affinity() -> None:
    assert canonicalize_genre("sonati") == "traditional"
    assert canonicalize_genre("sonnati") == "traditional"
    assert canonicalize_genre("rap") == "hip-hop"
    assert canonicalize_genre("pop irani") == "persian-pop"

    score_exact, tag_exact = genre_affinity(["sonati"], ["traditional"])
    assert score_exact >= 0.75
    assert tag_exact == "genre"

    score_family, tag_family = genre_affinity(["persian-pop"], ["pop"])
    assert score_family >= 0.70
    assert tag_family == "genre"

    score_adj, tag_adj = genre_affinity(["traditional"], ["fusion"])
    assert 0.4 <= score_adj <= 0.6
    assert tag_adj == "adjacent_genre"


def test_tempo_similarity_supports_half_and_double_time() -> None:
    assert tempo_similarity(120.0, 122.0) == 1.0
    assert tempo_similarity(70.0, 140.0) == 1.0
    assert tempo_similarity(140.0, 70.0) == 1.0
    # Half-time distance: 90 BPM vs 135 BPM (direct diff 45, half-time 67.5 vs 90 = 22.5)
    far = tempo_similarity(90.0, 135.0)
    assert far is not None and far < 0.72
    # Very far direct and octave-folded tempo: 95 vs 142 (diff 47, half 71 vs 95 = 24)
    assert tempo_similarity(60.0, 180.0) is not None
    assert tempo_similarity(None, 120.0) is None


def test_cold_start_similarity_uses_metadata_and_cooccurrence_without_embeddings() -> None:
    seed = TrackCandidate(
        track_id="seed-cold",
        artist_id="artist-seed",
        genres=["persian-pop"],
        moods=["romantic", "calm"],
        tempo=92.0,
        energy=0.42,
        valence=0.58,
    )
    strong_match = TrackCandidate(
        track_id="cand-strong",
        artist_id="artist-co",
        genres=["pop"],
        moods=["romantic", "calm"],
        tempo=94.0,
        energy=0.44,
        valence=0.60,
        related_artist_ids=["artist-seed"],
    )
    weak_match = TrackCandidate(
        track_id="cand-weak",
        artist_id="artist-metal",
        genres=["metal"],
        moods=["aggressive"],
        tempo=175.0,
        energy=0.96,
        valence=0.18,
    )

    strong_sim, strong_tags, strong_fb = compute_track_to_track_similarity(
        seed, strong_match, artist_cooccurrence={"artist-seed": {"artist-co": 0.9}}
    )
    weak_sim, _, weak_fb = compute_track_to_track_similarity(seed, weak_match)

    assert strong_fb is True
    assert weak_fb is True
    assert strong_sim > weak_sim + 0.5
    assert "genre" in strong_tags
    assert "mood" in strong_tags
    assert "tempo" in strong_tags
    assert "cooccurrence" in strong_tags


def test_sparse_cold_start_catalog_never_returns_empty() -> None:
    seeds = [TrackCandidate(track_id="new-seed", artist_id="a0")]
    candidates = [
        TrackCandidate(track_id=f"c-{i}", artist_id=f"a{i}", popularity=0.3 + i * 0.1)
        for i in range(1, 5)
    ]

    ranked = rank_metadata_candidates(seeds=seeds, candidates=candidates, limit=3)
    assert len(ranked) == 3
    assert ranked[0][0].track_id == "c-4"
    assert ranked[0][2] == ["catalog_fallback"]


def test_radio_continuation_cold_start_preserves_artist_diversity() -> None:
    engine = RecommendationEngine()
    seed = TrackCandidate(
        track_id="seed-1",
        artist_id="a_seed",
        genres=["traditional"],
        moods=["calm", "nostalgic"],
        tempo=84.0,
        energy=0.35,
        valence=0.45,
    )
    # 5 tracks from the same artist + tracks from other matching artists
    candidates = [
        TrackCandidate(
            track_id=f"same-artist-{i}",
            artist_id="a_dom",
            genres=["traditional"],
            moods=["calm", "nostalgic"],
            tempo=85.0,
            energy=0.36,
            valence=0.46,
            popularity=0.9,
        )
        for i in range(5)
    ] + [
        TrackCandidate(
            track_id=f"alt-{i}",
            artist_id=f"a_alt_{i}",
            genres=["traditional" if i % 2 == 0 else "fusion"],
            moods=["calm", "nostalgic"],
            tempo=86.0,
            energy=0.38,
            valence=0.48,
            popularity=0.65,
        )
        for i in range(6)
    ] + [seed]  # Must be auto-excluded in radio mode

    resp = engine.recommend(
        candidates=candidates,
        intent=MusicIntent(),
        profile=None,
        seed_tracks=[seed],
        mode="radio",
        limit=8,
        max_per_artist=2,
    )

    assert len(resp.tracks) == 8
    assert resp.mode == "radio"
    assert resp.used_metadata_fallback is True
    assert resp.embedding_coverage == 0.0

    ids = [t.track_id for t in resp.tracks]
    assert "seed-1" not in ids

    artist_map = {c.track_id: c.artist_id for c in candidates}
    artists = [artist_map[tid] for tid in ids]
    for idx in range(1, len(artists)):
        assert artists[idx] != artists[idx - 1], f"Consecutive same artist at {idx}: {artists}"
    assert artists.count("a_dom") <= 2


def test_playlist_completion_mixed_embeddings_and_cooccurrence() -> None:
    engine = RecommendationEngine()
    seed_with_emb = TrackCandidate(
        track_id="p1",
        artist_id="a1",
        genres=["rap"],
        moods=["energetic"],
        tempo=95.0,
        energy=0.78,
        valence=0.55,
        embedding=[1.0, 0.0, 0.0],
    )
    seed_cold = TrackCandidate(
        track_id="p2",
        artist_id="a2",
        genres=["hip-hop"],
        moods=["energetic"],
        tempo=96.0,
        energy=0.80,
        valence=0.58,
    )
    cand_matched_cooc = TrackCandidate(
        track_id="c-cooc",
        artist_id="a3",
        genres=["hip-hop"],
        moods=["energetic"],
        tempo=94.0,
        energy=0.79,
        valence=0.56,
        embedding=None,  # Newly ingested without embedding
    )
    cand_emb_unrelated = TrackCandidate(
        track_id="c-unrelated",
        artist_id="a4",
        genres=["classical"],
        moods=["calm"],
        tempo=62.0,
        energy=0.18,
        valence=0.40,
        embedding=[0.0, 1.0, 0.0],
    )
    cand_emb_close = TrackCandidate(
        track_id="c-emb-close",
        artist_id="a5",
        genres=["hip-hop"],
        moods=["energetic"],
        tempo=97.0,
        energy=0.77,
        valence=0.54,
        embedding=[0.95, 0.05, 0.0],
    )

    resp = engine.recommend(
        candidates=[
            seed_with_emb,
            seed_cold,
            cand_emb_unrelated,
            cand_matched_cooc,
            cand_emb_close,
        ],
        intent=MusicIntent(),
        profile=None,
        seed_tracks=[seed_with_emb, seed_cold],
        artist_cooccurrence={"a2": {"a3": 0.92}},
        mode="playlist_completion",
        limit=3,
    )

    assert len(resp.tracks) == 3
    ids = [t.track_id for t in resp.tracks]
    assert "p1" not in ids and "p2" not in ids
    assert ids[-1] == "c-unrelated"
    cooc_item = next(t for t in resp.tracks if t.track_id == "c-cooc")
    assert "cooccurrence" in cooc_item.matched_on
    assert cooc_item.seed_similarity_score is not None and cooc_item.seed_similarity_score > 0.7
    assert resp.embedding_coverage is not None and 0.0 < resp.embedding_coverage < 1.0


def test_internal_radio_and_playlist_endpoints_and_cache_isolation() -> None:
    client = TestClient(app)

    candidates = [
        {
            "track_id": "t-pop-1",
            "artist_id": "ap1",
            "genres": ["persian-pop"],
            "moods": ["romantic"],
            "tempo": 92.0,
            "energy": 0.45,
            "valence": 0.62,
        },
        {
            "track_id": "t-rap-1",
            "artist_id": "ar1",
            "genres": ["hip-hop"],
            "moods": ["energetic"],
            "tempo": 100.0,
            "energy": 0.85,
            "valence": 0.65,
        },
        {
            "track_id": "t-sonati-1",
            "artist_id": "as1",
            "genres": ["traditional"],
            "moods": ["calm", "nostalgic"],
            "tempo": 78.0,
            "energy": 0.30,
            "valence": 0.45,
        },
    ]

    radio_resp = client.post(
        "/internal/v1/radio/continue",
        json={
            "user_id": "u-cold",
            "message": "ashegune",
            "seed_tracks": [
                {
                    "track_id": "seed-love",
                    "artist_id": "a-love",
                    "genres": ["pop"],
                    "moods": ["romantic"],
                    "tempo": 90.0,
                    "energy": 0.42,
                    "valence": 0.60,
                }
            ],
            "candidates": candidates,
            "limit": 3,
        },
    )
    assert radio_resp.status_code == 200
    r_data = radio_resp.json()
    assert r_data["mode"] == "radio"
    assert r_data["used_metadata_fallback"] is True
    assert r_data["tracks"][0]["track_id"] == "t-pop-1"

    playlist_resp = client.post(
        "/internal/v1/playlists/complete",
        json={
            "user_id": "u-cold",
            "seed_tracks": [
                {
                    "track_id": "seed-rap",
                    "artist_id": "a-rap",
                    "genres": ["rap"],
                    "moods": ["energetic"],
                    "tempo": 98.0,
                    "energy": 0.84,
                    "valence": 0.62,
                }
            ],
            "candidates": candidates,
            "limit": 3,
        },
    )
    assert playlist_resp.status_code == 200
    p_data = playlist_resp.json()
    assert p_data["mode"] == "playlist_completion"
    assert p_data["used_metadata_fallback"] is True
    assert p_data["tracks"][0]["track_id"] == "t-rap-1"

    # Cache isolation across different seeds on /internal/v1/recommendations
    rec_a = client.post(
        "/internal/v1/recommendations",
        json={
            "user_id": "u-cache",
            "mode": "radio",
            "seed_tracks": [
                {"track_id": "s-rap", "artist_id": "ar0", "genres": ["rap"], "moods": ["energetic"]}
            ],
            "candidates": candidates,
            "limit": 3,
        },
    )
    rec_b = client.post(
        "/internal/v1/recommendations",
        json={
            "user_id": "u-cache",
            "mode": "radio",
            "seed_tracks": [
                {
                    "track_id": "s-son",
                    "artist_id": "as0",
                    "genres": ["sonati"],
                    "moods": ["nostalgic"],
                }
            ],
            "candidates": candidates,
            "limit": 3,
        },
    )
    assert rec_a.status_code == 200 and rec_b.status_code == 200
    assert rec_b.json()["cache_hit"] is False
    assert rec_a.json()["tracks"][0]["track_id"] == "t-rap-1"
    assert rec_b.json()["tracks"][0]["track_id"] == "t-sonati-1"
