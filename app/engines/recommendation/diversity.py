from __future__ import annotations

from dataclasses import replace

from app.domain.intelligence.schemas import TrackCandidate
from app.engines.recommendation.continuation import (
    cosine_similarity as _cosine_similarity,
)
from app.engines.recommendation.continuation import (
    genre_affinity,
    tempo_similarity,
)
from app.engines.recommendation.ranker import ScoredCandidate, is_adjacent_genre

DEFAULT_BATCH_WINDOW = 20
EXPLORATION_REASON_CODE = "EXPLORATION_OUTSIDE_HABIT"
EXPLORATION_REASON_FA = "کشف تازه بیرون از عادت"


def track_similarity(a: TrackCandidate, b: TrackCandidate) -> float:
    """Estimate similarity using embeddings when present, otherwise metadata overlap."""
    if a.embedding and b.embedding and len(a.embedding) == len(b.embedding):
        return _cosine_similarity(a.embedding, b.embedding)

    sim = 0.0
    if a.artist_id and a.artist_id == b.artist_id:
        sim += 0.55
    if a.album_id and a.album_id == b.album_id:
        sim += 0.25

    if a.genres and b.genres:
        g_sim, _ = genre_affinity(a.genres, b.genres)
        sim += 0.20 * g_sim

    ma, mb = {m.lower() for m in a.moods if m}, {m.lower() for m in b.moods if m}
    if ma and mb:
        sim += 0.12 * (len(ma & mb) / len(ma | mb))

    t_sim = tempo_similarity(a.tempo, b.tempo)
    if t_sim is not None:
        sim += 0.08 * t_sim

    if a.energy is not None and b.energy is not None:
        sim += 0.10 * max(0.0, 1.0 - abs(a.energy - b.energy) * 2.0)

    if a.valence is not None and b.valence is not None:
        sim += 0.06 * max(0.0, 1.0 - abs(a.valence - b.valence) * 2.0)

    return max(0.0, min(1.0, sim))


def _window_artist_count(
    selected: list[tuple[ScoredCandidate, float]],
    artist_id: str,
    window_size: int = DEFAULT_BATCH_WINDOW,
) -> int:
    if not artist_id:
        return 0
    window = selected[max(0, len(selected) - (window_size - 1)) :]
    return sum(1 for item, _ in window if item.candidate.artist_id == artist_id)


def _violates_constraints(
    track: TrackCandidate,
    selected: list[tuple[ScoredCandidate, float]],
    album_counts: dict[str, int],
    max_per_artist: int,
    max_per_album: int,
    enforce_no_consecutive: bool,
    enforce_artist_window: bool,
    enforce_album_cap: bool,
    window_size: int = DEFAULT_BATCH_WINDOW,
) -> bool:
    artist_id = track.artist_id
    if artist_id:
        if (
            enforce_no_consecutive
            and selected
            and selected[-1][0].candidate.artist_id == artist_id
        ):
            return True
        if (
            enforce_artist_window
            and _window_artist_count(selected, artist_id, window_size) >= max_per_artist
        ):
            return True
    if (
        enforce_album_cap
        and track.album_id
        and album_counts.get(track.album_id, 0) >= max_per_album
    ):
        return True
    return False


def select_with_mmr(
    ranked: list[ScoredCandidate],
    limit: int,
    mmr_lambda: float = 0.72,
    max_per_artist: int = 2,
    max_per_album: int = 2,
    artist_window_size: int = DEFAULT_BATCH_WINDOW,
) -> list[tuple[ScoredCandidate, float]]:
    """Maximal Marginal Relevance selection with sliding-window artist spacing.

    Guarantees (whenever enough distinct candidates exist):
    - No 2 consecutive tracks by the same artist.
    - At most ``max_per_artist`` tracks by the same artist per ``artist_window_size`` batch.
    - At most ``max_per_album`` tracks per album.

    MMR(t) = lambda * Rel(t) - (1 - lambda) * max_{s in Selected} Sim(t, s)
    """
    selected: list[tuple[ScoredCandidate, float]] = []
    remaining = list(ranked)
    album_counts: dict[str, int] = {}

    # Progressive fallback tiers so we never return fewer tracks than possible
    # while keeping artist spacing as strict as the catalog allows.
    tiers = (
        (True, True, True),   # strict: no consecutive, window cap, album cap
        (True, True, False),  # relax album cap
        (True, False, False), # relax artist window cap, keep no consecutive
        (False, False, False),  # last resort for single-artist catalogs
    )

    while remaining and len(selected) < limit:
        chosen_idx = -1
        chosen_div = 1.0

        for enforce_consec, enforce_window, enforce_album in tiers:
            best_idx = -1
            best_mmr = -1e9
            best_div = 1.0

            for idx, item in enumerate(remaining):
                track = item.candidate
                if _violates_constraints(
                    track=track,
                    selected=selected,
                    album_counts=album_counts,
                    max_per_artist=max_per_artist,
                    max_per_album=max_per_album,
                    enforce_no_consecutive=enforce_consec,
                    enforce_artist_window=enforce_window,
                    enforce_album_cap=enforce_album,
                    window_size=artist_window_size,
                ):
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

            if best_idx >= 0:
                chosen_idx = best_idx
                chosen_div = best_div
                break

        if chosen_idx < 0:
            break

        chosen = remaining.pop(chosen_idx)
        selected.append((chosen, round(chosen_div, 4)))
        if chosen.candidate.album_id:
            album_counts[chosen.candidate.album_id] = (
                album_counts.get(chosen.candidate.album_id, 0) + 1
            )

    return selected


def _is_eligible_exploration(
    item: ScoredCandidate,
    preferred_genres: set[str],
) -> bool:
    """High-quality gate so exploration never injects skipped or avoided tracks."""
    if item.skip_penalty >= 0.25:
        return False
    if item.context_score < 0.45:
        return False
    if item.candidate.is_previously_heard or item.candidate.is_liked:
        return False
    if item.is_adjacent_exploration or item.category == "unexpected":
        return True
    if preferred_genres and item.candidate.genres:
        if is_adjacent_genre(item.candidate.genres, preferred_genres):
            return True
        track_genres = {g.lower() for g in item.candidate.genres if g}
        if track_genres and not (track_genres & preferred_genres) and item.score >= 0.35:
            return True
    return False


def _can_insert_at(
    items: list[ScoredCandidate],
    idx: int,
    candidate: ScoredCandidate,
    max_per_artist: int,
    window_size: int = DEFAULT_BATCH_WINDOW,
) -> bool:
    artist_id = candidate.candidate.artist_id
    if not artist_id:
        return True
    if idx > 0 and items[idx - 1].candidate.artist_id == artist_id:
        return False
    if idx < len(items) and items[idx].candidate.artist_id == artist_id:
        return False
    # Check sliding windows covering idx
    hypothetical = items[:idx] + [candidate] + items[idx:]
    start = max(0, idx - window_size + 1)
    end = min(len(hypothetical) - window_size + 1, idx + 1)
    if end <= start:
        return sum(1 for x in hypothetical if x.candidate.artist_id == artist_id) <= max_per_artist
    for w_start in range(start, end):
        window = hypothetical[w_start : w_start + window_size]
        if sum(1 for x in window if x.candidate.artist_id == artist_id) > max_per_artist:
            return False
    return True


def _recompute_diversity_scores(
    items: list[ScoredCandidate],
) -> list[tuple[ScoredCandidate, float]]:
    result: list[tuple[ScoredCandidate, float]] = []
    for idx, item in enumerate(items):
        if idx == 0:
            div = 1.0
        else:
            max_sim = max(
                track_similarity(item.candidate, prev.candidate) for prev in items[:idx]
            )
            div = 1.0 - max_sim
        result.append((item, round(div, 4)))
    return result


def balance_zones(
    ranked: list[ScoredCandidate],
    limit: int,
    discovery_level: float = 0.4,
    mmr_lambda: float = 0.72,
    max_per_artist: int = 2,
    max_per_album: int = 2,
    preferred_genres: set[str] | None = None,
    exploration_ratio: float | None = None,
    artist_window_size: int = DEFAULT_BATCH_WINDOW,
) -> list[tuple[ScoredCandidate, float]]:
    """Balance Familiar / Discovery / Unexpected zones while keeping MMR spacing.

    Reserves ~15–20% exploration slots (by default) from high-quality adjacent
    genres/moods to avoid filter bubbles while strictly enforcing no consecutive
    same-artist tracks and max ``max_per_artist`` per 20-item window.
    """
    if not ranked or limit <= 0:
        return []

    pref_genres = {g.lower() for g in (preferred_genres or set()) if g}

    # Reserve ~15–20% exploration slots for batches of 5+ (or explicit ratio)
    if exploration_ratio is not None:
        eff_explore_ratio = max(0.0, min(0.5, exploration_ratio))
    elif limit >= 5:
        eff_explore_ratio = min(0.20, max(0.15, 0.15 + 0.05 * discovery_level))
    else:
        eff_explore_ratio = 0.0

    target_explore = round(limit * eff_explore_ratio) if eff_explore_ratio > 0 else 0

    if len(ranked) <= limit:
        selected = select_with_mmr(
            ranked, limit, mmr_lambda, max_per_artist, max_per_album, artist_window_size
        )
        return selected

    # Identify high-quality adjacent exploration pool (quality-gated)
    exploration_pool = [
        item for item in ranked if _is_eligible_exploration(item, pref_genres)
    ]
    exploration_pool.sort(
        key=lambda x: (
            1 if x.is_adjacent_exploration else 0,
            0.55 * x.context_score + 0.25 * x.candidate.popularity + 0.20 * x.freshness_score,
        ),
        reverse=True,
    )
    explore_ids = {item.candidate.track_id for item in exploration_pool}

    # Core zone quotas (excluding reserved exploration slots)
    core_limit = max(0, limit - min(target_explore, len(exploration_pool)))
    unexpected_ratio = min(0.25, max(0.05, 0.05 + discovery_level * 0.15))
    discovery_ratio = min(0.55, max(0.25, 0.30 + discovery_level * 0.20))
    familiar_ratio = max(0.20, 1.0 - unexpected_ratio - discovery_ratio)

    target_f = round(core_limit * familiar_ratio)
    target_u = round(core_limit * unexpected_ratio)
    target_d = max(0, core_limit - target_f - target_u)

    familiar_pool = [
        c for c in ranked if c.category == "familiar" and c.candidate.track_id not in explore_ids
    ]
    discovery_pool = [
        c for c in ranked if c.category == "discovery" and c.candidate.track_id not in explore_ids
    ]
    unexpected_pool = [
        c for c in ranked if c.category == "unexpected" and c.candidate.track_id not in explore_ids
    ]

    picks: list[ScoredCandidate] = []
    seen_ids: set[str] = set()

    for pool, quota in (
        (familiar_pool, target_f),
        (discovery_pool, target_d),
        (unexpected_pool, target_u),
    ):
        added = 0
        for item in pool:
            if added >= quota:
                break
            if item.candidate.track_id not in seen_ids:
                picks.append(item)
                seen_ids.add(item.candidate.track_id)
                added += 1

    # Fill candidate pool for MMR headroom from non-exploration ranked items first
    for item in ranked:
        if len(picks) >= min(len(ranked), max(core_limit, limit) * 2):
            break
        if item.candidate.track_id not in seen_ids and item.candidate.track_id not in explore_ids:
            picks.append(item)
            seen_ids.add(item.candidate.track_id)

    # Top up with exploration items if core pool lacks enough items OR distinct artist
    # capacity to fill core_limit without violating max_per_artist / consecutive spacing.
    def _artist_capacity(items: list[ScoredCandidate]) -> int:
        counts: dict[str, int] = {}
        unlimited = 0
        for it in items:
            aid = it.candidate.artist_id
            if not aid:
                unlimited += 1
            else:
                counts[aid] = counts.get(aid, 0) + 1
        return unlimited + sum(min(c, max_per_artist) for c in counts.values())

    if len(picks) < core_limit or _artist_capacity(picks) < core_limit:
        reserve_count = min(target_explore, len(exploration_pool))
        overflow_explore = exploration_pool[reserve_count:] + exploration_pool[:reserve_count]
        for item in overflow_explore:
            if len(picks) >= core_limit and _artist_capacity(picks) >= core_limit:
                break
            if item.candidate.track_id not in seen_ids:
                picks.append(item)
                seen_ids.add(item.candidate.track_id)

    core_selected = [
        item
        for item, _ in select_with_mmr(
            picks,
            core_limit,
            mmr_lambda,
            max_per_artist,
            max_per_album,
            artist_window_size,
        )
    ]

    if target_explore <= 0 or not exploration_pool:
        # Still fill up to limit if core_selected came up short
        if len(core_selected) < limit:
            chosen_ids = {c.candidate.track_id for c in core_selected}
            extras = [c for c in ranked if c.candidate.track_id not in chosen_ids]
            return select_with_mmr(
                core_selected + extras,
                limit,
                mmr_lambda,
                max_per_artist,
                max_per_album,
                artist_window_size,
            )
        return _recompute_diversity_scores(core_selected)

    # Select distinct exploration picks respecting artist caps
    core_ids = {c.candidate.track_id for c in core_selected}
    merged = list(core_selected)
    inserted = 0
    explore_artists_used: dict[str, int] = {}

    # Evenly spaced target slots across the list (avoiding rank 0 when core exists)
    desired_slots = [
        min(
            limit - 1,
            max(1, round((i + 0.75) * limit / target_explore) - 1),
        )
        for i in range(target_explore)
    ]

    for cand in exploration_pool:
        if inserted >= target_explore or len(merged) >= limit:
            break
        if cand.candidate.track_id in core_ids:
            continue
        if cand.candidate.artist_id and explore_artists_used.get(cand.candidate.artist_id, 0) >= 1:
            continue

        tagged = replace(
            cand,
            category="unexpected",
            reason_code=EXPLORATION_REASON_CODE,
            reason=EXPLORATION_REASON_FA,
        )
        target_idx = min(desired_slots[inserted], len(merged))

        # Find nearest insertion index that respects sliding-window artist spacing
        placed = False
        for offset in range(len(merged) + 1):
            for try_idx in (target_idx + offset, target_idx - offset):
                if 0 <= try_idx <= len(merged) and _can_insert_at(
                    merged, try_idx, tagged, max_per_artist, artist_window_size
                ):
                    # Keep top slot focused on core relevance when possible
                    if try_idx == 0 and offset == 0 and len(merged) > 0:
                        continue
                    merged.insert(try_idx, tagged)
                    core_ids.add(tagged.candidate.track_id)
                    if tagged.candidate.artist_id:
                        explore_artists_used[tagged.candidate.artist_id] = (
                            explore_artists_used.get(tagged.candidate.artist_id, 0) + 1
                        )
                    inserted += 1
                    placed = True
                    break
            if placed:
                break

    # If we still have room below limit, fill with remaining ranked items under MMR
    if len(merged) < limit:
        chosen_ids = {c.candidate.track_id for c in merged}
        leftovers = [c for c in ranked if c.candidate.track_id not in chosen_ids]
        return select_with_mmr(
            merged + leftovers,
            limit,
            mmr_lambda,
            max_per_artist,
            max_per_album,
            artist_window_size,
        )

    return _recompute_diversity_scores(merged[:limit])
