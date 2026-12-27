from __future__ import annotations

import math

from app.domain.intelligence.schemas import TrackCandidate
from app.engines.recommendation.ranker import ScoredCandidate


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def track_similarity(a: TrackCandidate, b: TrackCandidate) -> float:
    """Estimate similarity using embeddings when present, otherwise metadata overlap."""
    if a.embedding and b.embedding:
        return _cosine_similarity(a.embedding, b.embedding)

    sim = 0.0
    if a.artist_id and a.artist_id == b.artist_id:
        sim += 0.55
    if a.album_id and a.album_id == b.album_id:
        sim += 0.25

    ga, gb = {g.lower() for g in a.genres}, {g.lower() for g in b.genres}
    if ga and gb:
        sim += 0.20 * (len(ga & gb) / len(ga | gb))

    if a.energy is not None and b.energy is not None:
        sim += 0.10 * max(0.0, 1.0 - abs(a.energy - b.energy) * 2.0)

    return max(0.0, min(1.0, sim))


def select_with_mmr(
    ranked: list[ScoredCandidate],
    limit: int,
    mmr_lambda: float = 0.72,
    max_per_artist: int = 2,
    max_per_album: int = 2,
) -> list[tuple[ScoredCandidate, float]]:
    """Maximal Marginal Relevance selection with artist & album repetition caps.

    MMR(t) = lambda * Rel(t) - (1 - lambda) * max_{s in Selected} Sim(t, s)
    """
    selected: list[tuple[ScoredCandidate, float]] = []
    remaining = list(ranked)
    artist_counts: dict[str, int] = {}
    album_counts: dict[str, int] = {}

    while remaining and len(selected) < limit:
        best_idx = -1
        best_mmr = -1e9
        best_div = 1.0

        for idx, item in enumerate(remaining):
            track = item.candidate
            if track.artist_id and artist_counts.get(track.artist_id, 0) >= max_per_artist:
                continue
            if track.album_id and album_counts.get(track.album_id, 0) >= max_per_album:
                continue

            if not selected:
                max_sim = 0.0
            else:
                max_sim = max(track_similarity(track, s[0].candidate) for s in selected)

            diversity = 1.0 - max_sim
            mmr_score = mmr_lambda * item.score - (1.0 - mmr_lambda) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
                best_div = diversity

        if best_idx < 0:
            # Relax repetition caps if catalog is small so we still fill limit
            if max_per_artist < limit:
                max_per_artist = limit
                max_per_album = limit
                continue
            break

        chosen = remaining.pop(best_idx)
        selected.append((chosen, round(best_div, 4)))
        if chosen.candidate.artist_id:
            artist_counts[chosen.candidate.artist_id] = artist_counts.get(chosen.candidate.artist_id, 0) + 1
        if chosen.candidate.album_id:
            album_counts[chosen.candidate.album_id] = album_counts.get(chosen.candidate.album_id, 0) + 1

    return selected


def balance_zones(
    ranked: list[ScoredCandidate],
    limit: int,
    discovery_level: float = 0.4,
    mmr_lambda: float = 0.72,
    max_per_artist: int = 2,
    max_per_album: int = 2,
) -> list[tuple[ScoredCandidate, float]]:
    """Balance Familiar / Discovery / Unexpected zones while keeping MMR diversity."""
    if len(ranked) <= limit:
        return select_with_mmr(ranked, limit, mmr_lambda, max_per_artist, max_per_album)

    # Default 50/30/20 shifted smoothly by discovery_level
    unexpected_ratio = min(0.35, max(0.10, 0.10 + discovery_level * 0.25))
    discovery_ratio = min(0.55, max(0.20, 0.25 + discovery_level * 0.20))
    familiar_ratio = max(0.15, 1.0 - unexpected_ratio - discovery_ratio)

    target_f = round(limit * familiar_ratio)
    target_u = round(limit * unexpected_ratio)
    target_d = max(0, limit - target_f - target_u)

    familiar_pool = [c for c in ranked if c.category == "familiar"]
    discovery_pool = [c for c in ranked if c.category == "discovery"]
    unexpected_pool = [c for c in ranked if c.category == "unexpected"]

    picks: list[ScoredCandidate] = []
    seen_ids: set[str] = set()

    for pool, quota in ((familiar_pool, target_f), (discovery_pool, target_d), (unexpected_pool, target_u)):
        for item in pool:
            if len([p for p in picks if p.category == item.category]) >= quota:
                break
            if item.candidate.track_id not in seen_ids:
                picks.append(item)
                seen_ids.add(item.candidate.track_id)

    # Fill any shortfall from remaining top-ranked items
    for item in ranked:
        if len(picks) >= min(len(ranked), limit * 2):
            break
        if item.candidate.track_id not in seen_ids:
            picks.append(item)
            seen_ids.add(item.candidate.track_id)

    return select_with_mmr(picks, limit, mmr_lambda, max_per_artist, max_per_album)
