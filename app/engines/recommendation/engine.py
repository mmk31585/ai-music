from __future__ import annotations

import uuid

from app.domain.intelligence.schemas import (
    MusicIntent,
    RecommendationItem,
    RecommendationResponse,
    TasteProfile,
    TrackCandidate,
)
from app.engines.recommendation.diversity import balance_zones
from app.engines.recommendation.ranker import score_candidates


class RecommendationEngine:
    """Orchestrates Context + Taste -> Ranking -> MMR Diversity -> Zone Balancing."""

    MODEL_VERSION = "ranker-v1"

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
    ) -> RecommendationResponse:
        rec_id = str(uuid.uuid4())
        excluded = set(exclude_track_ids or [])
        pool = [c for c in candidates if c.track_id not in excluded]

        if not pool:
            return RecommendationResponse(
                recommendation_id=rec_id,
                context_id=context_id,
                strategy=strategy,
                model_version=self.MODEL_VERSION,
                context_summary=intent.summary,
                tracks=[],
            )

        ranked = score_candidates(pool, intent=intent, profile=profile, strategy=strategy)
        selected = balance_zones(
            ranked,
            limit=limit,
            discovery_level=intent.discovery_level,
            mmr_lambda=mmr_lambda,
            max_per_artist=max_per_artist,
            max_per_album=max_per_album,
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
            )
            for idx, (sc, div_score) in enumerate(selected)
        ]

        return RecommendationResponse(
            recommendation_id=rec_id,
            context_id=context_id,
            strategy=strategy,
            model_version=self.MODEL_VERSION,
            context_summary=intent.summary,
            tracks=items,
        )
