from __future__ import annotations

import uuid
from datetime import datetime

from app.domain.intelligence.schemas import (
    MusicIntent,
    RecommendationItem,
    RecommendationResponse,
    TasteProfile,
    TimeOfDay,
    TrackCandidate,
)
from app.engines.recommendation.continuation import build_seed_intent, canonicalize_genres
from app.engines.recommendation.diversity import balance_zones
from app.engines.recommendation.ranker import score_candidates


class RecommendationEngine:
    """Orchestrates Context + Taste -> Ranking -> MMR Diversity -> Zone Balancing."""

    MODEL_VERSION = "ranker-v2"

    def recommend(
        self,
        candidates: list[TrackCandidate],
        intent: MusicIntent,
        profile: TasteProfile | None,
        strategy: str = "context_aware",
        limit: int = 20,
        exclude_track_ids: list[str] | None = None,
        max_per_artist: int = 2,
        max_per_album: int = 2,
        mmr_lambda: float = 0.72,
        context_id: str | None = None,
        time_of_day: TimeOfDay | None = None,
        exploration_ratio: float | None = None,
        now: datetime | None = None,
        seed_tracks: list[TrackCandidate] | None = None,
        artist_cooccurrence: dict[str, dict[str, float]] | None = None,
        mode: str = "standard",
    ) -> RecommendationResponse:
        rec_id = str(uuid.uuid4())
        seeds = list(seed_tracks or [])
        excluded = set(exclude_track_ids or [])
        if seeds and mode in ("radio", "playlist_completion"):
            excluded.update(s.track_id for s in seeds if s.track_id)
        pool = [c for c in candidates if c.track_id not in excluded]

        if not pool:
            return RecommendationResponse(
                recommendation_id=rec_id,
                context_id=context_id,
                strategy=strategy,
                model_version=self.MODEL_VERSION,
                context_summary=intent.summary,
                tracks=[],
                mode=mode,
            )

        effective_intent = intent
        if seeds and (
            intent.intent == "contextual_discovery"
            and not intent.activity
            and intent.mood in ([], ["balanced"])
            and not intent.desired_genres
        ):
            effective_intent = build_seed_intent(seeds, base_intent=None)
            if intent.time_of_day and effective_intent.time_of_day is None:
                effective_intent.time_of_day = intent.time_of_day

        effective_tod = time_of_day or effective_intent.time_of_day
        ranked = score_candidates(
            pool,
            intent=effective_intent,
            profile=profile,
            strategy=strategy,
            time_of_day=effective_tod,
            now=now,
            seed_tracks=seeds or None,
            artist_cooccurrence=artist_cooccurrence,
            mode=mode,
        )

        # Compute embedding coverage and fallback usage for observability
        embedding_coverage: float | None = None
        used_metadata_fallback = False
        if seeds:
            all_ref = [*seeds, *pool]
            with_emb = sum(1 for t in all_ref if t.embedding)
            embedding_coverage = round(with_emb / max(1, len(all_ref)), 3)
            seed_with_emb = sum(1 for s in seeds if s.embedding)
            cand_with_emb = sum(1 for c in pool if c.embedding)
            used_metadata_fallback = seed_with_emb == 0 or cand_with_emb == 0

        preferred_genres = (
            canonicalize_genres(profile.preferred_genres.keys())
            if profile and profile.preferred_genres
            else canonicalize_genres(effective_intent.desired_genres)
        )
        selected = balance_zones(
            ranked,
            limit=limit,
            discovery_level=effective_intent.discovery_level,
            mmr_lambda=mmr_lambda,
            max_per_artist=max_per_artist,
            max_per_album=max_per_album,
            preferred_genres=preferred_genres,
            exploration_ratio=exploration_ratio,
        )

        items = [
            RecommendationItem(
                track_id=sc.candidate.track_id,
                rank=idx + 1,
                score=sc.score,
                relevance_score=sc.relevance_score,
                taste_score=sc.taste_score,
                context_score=sc.context_score,
                novelty_score=sc.novelty_score,
                diversity_score=div_score,
                category=sc.category,  # type: ignore[arg-type]
                reason_code=sc.reason_code,
                reason=sc.reason,
                freshness_score=sc.freshness_score,
                repeat_affinity_score=sc.repeat_affinity_score,
                skip_penalty=sc.skip_penalty,
                matched_on=list(sc.matched_on or []),
                seed_similarity_score=sc.seed_similarity_score,
            )
            for idx, (sc, div_score) in enumerate(selected)
        ]

        return RecommendationResponse(
            recommendation_id=rec_id,
            context_id=context_id,
            strategy=strategy,
            model_version=self.MODEL_VERSION,
            context_summary=effective_intent.summary,
            tracks=items,
            used_metadata_fallback=used_metadata_fallback,
            embedding_coverage=embedding_coverage,
            mode=mode,
        )
