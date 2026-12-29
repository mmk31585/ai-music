"""Cold-start-safe track similarity, radio continuation, and smart playlist completion.

Designed to work with **zero** heavy ML dependencies:
- Uses dense audio embeddings when present on both seed and candidate tracks.
- Gracefully falls back to metadata signals (canonical + adjacent genres, moods,
  tempo with half/double-time awareness, energy, valence, artist co-occurrence)
  for newly ingested / cold-start tracks without audio embeddings.
- Never drops valid candidates just because embeddings or optional fields are missing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from app.domain.intelligence.schemas import (
    EnergyRange,
    MusicIntent,
    TrackCandidate,
    ValenceRange,
)

# Canonical genre normalization (shared by parser, ranker, diversity, similarity)
GENRE_CANONICAL_MAP: dict[str, str] = {
    "sonati": "traditional",
    "sonnati": "traditional",
    "persian-classical": "traditional",
    "iranian-classical": "traditional",
    "iranian-traditional": "traditional",
    "rap": "hip-hop",
    "hiphop": "hip-hop",
    "hip hop": "hip-hop",
    "lofi": "lo-fi",
    "lo fi": "lo-fi",
    "rnb": "r&b",
    "irani-pop": "persian-pop",
    "persian pop": "persian-pop",
    "farsi-pop": "persian-pop",
    "pop-irani": "persian-pop",
    "pop irani": "persian-pop",
    "alt": "alternative",
    "synthpop": "synth-pop",
    "dreampop": "dream-pop",
    "postrock": "post-rock",
}

# Tight genre families where two labels represent nearly the same listener intent
_SAME_FAMILY_GENRES: tuple[frozenset[str], ...] = (
    frozenset({"persian-pop", "pop"}),
    frozenset({"traditional", "persian-classical", "sonnati", "sonati"}),
    frozenset({"hip-hop", "rap", "trap"}),
    frozenset({"electronic", "downtempo", "synth-pop", "house", "techno"}),
)

# Adjacent genre graph for discovery / similarity fallback
ADJACENT_GENRES: dict[str, set[str]] = {
    "pop": {"indie", "r&b", "electronic", "synth-pop", "alternative", "persian-pop"},
    "persian-pop": {"pop", "fusion", "r&b", "electronic", "indie"},
    "indie": {"alternative", "dream-pop", "folk", "pop", "ambient", "rock"},
    "alternative": {"indie", "rock", "pop", "dream-pop", "post-rock"},
    "rock": {"alternative", "indie", "classic-rock", "post-rock", "blues", "metal"},
    "electronic": {"ambient", "downtempo", "synth-pop", "house", "techno", "pop", "lo-fi"},
    "ambient": {"electronic", "classical", "downtempo", "lo-fi", "neoclassical", "indie"},
    "downtempo": {"ambient", "electronic", "lo-fi", "trip-hop", "chill"},
    "traditional": {"fusion", "classical", "folk", "world", "persian-pop"},
    "fusion": {"traditional", "jazz", "electronic", "world", "folk", "persian-pop"},
    "hip-hop": {"r&b", "trap", "lo-fi", "electronic", "rap", "soul"},
    "rap": {"hip-hop", "trap", "r&b", "lo-fi"},
    "trap": {"hip-hop", "rap", "electronic", "r&b"},
    "jazz": {"blues", "soul", "fusion", "lo-fi", "r&b", "classical"},
    "classical": {"neoclassical", "ambient", "traditional", "soundtrack", "jazz"},
    "neoclassical": {"classical", "ambient", "soundtrack", "indie"},
    "lo-fi": {"ambient", "jazz", "hip-hop", "electronic", "downtempo"},
    "r&b": {"soul", "hip-hop", "pop", "jazz", "persian-pop"},
    "soul": {"r&b", "jazz", "blues", "hip-hop"},
    "folk": {"indie", "acoustic", "traditional", "fusion", "blues"},
    "acoustic": {"folk", "indie", "pop", "singer-songwriter"},
    "blues": {"jazz", "soul", "rock", "folk"},
    "world": {"fusion", "traditional", "folk", "ambient"},
    "metal": {"rock", "alternative", "classic-rock"},
}


def canonicalize_genre(genre: str) -> str:
    """Normalize genre aliases (e.g. ``sonati`` -> ``traditional``, ``rap`` -> ``hip-hop``)."""
    cleaned = genre.strip().lower()
    return GENRE_CANONICAL_MAP.get(cleaned, cleaned)


def canonicalize_genres(genres: Iterable[str]) -> set[str]:
    return {canonicalize_genre(g) for g in genres if g and g.strip()}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute clamped cosine similarity [0, 1] without requiring numpy."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def genre_affinity(
    genres_a: Iterable[str],
    genres_b: Iterable[str],
) -> tuple[float, str | None]:
    """Compute genre affinity score [0, 1] and transparency tag."""
    ca = canonicalize_genres(genres_a)
    cb = canonicalize_genres(genres_b)
    if not ca or not cb:
        return 0.0, None

    exact_overlap = ca & cb
    if exact_overlap:
        jaccard = len(exact_overlap) / len(ca | cb)
        # Ensure strong match when candidate includes seed's genre even with extra subgenres
        return min(1.0, max(0.75, 0.55 + 0.45 * jaccard)), "genre"

    # Check tight genre families (e.g. persian-pop <-> pop)
    for family in _SAME_FAMILY_GENRES:
        if (ca & family) and (cb & family):
            return 0.72, "genre"

    # Check adjacent genres
    adj: set[str] = set()
    for g in ca:
        adj.update(ADJACENT_GENRES.get(g, set()))
    if cb & adj:
        return 0.48, "adjacent_genre"

    return 0.0, None


def tempo_similarity(bpm_a: float | None, bpm_b: float | None) -> float | None:
    """Compute tempo similarity [0, 1] with half-time / double-time awareness."""
    if bpm_a is None or bpm_b is None or bpm_a <= 0 or bpm_b <= 0:
        return None
    best_diff = min(
        abs(bpm_a - bpm_b),
        abs(bpm_a - bpm_b * 2.0),
        abs(bpm_a - bpm_b * 0.5),
    )
    if best_diff <= 6.0:
        return 1.0
    if best_diff >= 60.0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (best_diff - 6.0) / 54.0))


def compute_artist_cooccurrence(
    seed: TrackCandidate,
    candidate: TrackCandidate,
    artist_cooccurrence: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate artist co-occurrence affinity [0, 1] from explicit graph or hints."""
    best = 0.0
    if candidate.cooccurrence_score is not None:
        best = max(best, candidate.cooccurrence_score)

    if artist_cooccurrence and seed.artist_id and candidate.artist_id:
        direct = artist_cooccurrence.get(seed.artist_id, {}).get(candidate.artist_id)
        reverse = artist_cooccurrence.get(candidate.artist_id, {}).get(seed.artist_id)
        if direct is not None:
            best = max(best, direct)
        if reverse is not None:
            best = max(best, reverse)

    if seed.artist_id and seed.artist_id in candidate.related_artist_ids:
        best = max(best, 0.85)
    if candidate.artist_id and candidate.artist_id in seed.related_artist_ids:
        best = max(best, 0.85)

    if seed.related_artist_ids and candidate.related_artist_ids:
        sa = set(seed.related_artist_ids)
        cb = set(candidate.related_artist_ids)
        overlap = len(sa & cb) / len(sa | cb)
        if overlap > 0:
            best = max(best, min(0.75, 0.35 + 0.5 * overlap))

    return max(0.0, min(1.0, best))


def compute_track_to_track_similarity(
    seed: TrackCandidate,
    candidate: TrackCandidate,
    artist_cooccurrence: dict[str, dict[str, float]] | None = None,
) -> tuple[float, list[str], bool]:
    """Score similarity between one seed track and one candidate.

    Returns ``(similarity_score, matched_on_tags, used_metadata_fallback)``.
    """
    matched_on: list[str] = []
    weighted_sum = 0.0
    weight_total = 0.0

    # 1. Genre / adjacent genre signal
    if seed.genres and candidate.genres:
        g_score, g_tag = genre_affinity(seed.genres, candidate.genres)
        weighted_sum += 0.30 * g_score
        weight_total += 0.30
        if g_tag and g_score > 0:
            matched_on.append(g_tag)

    # 2. Mood signal
    sm = {m.strip().lower() for m in seed.moods if m and m.strip()}
    cm = {m.strip().lower() for m in candidate.moods if m and m.strip()}
    if sm and cm:
        m_score = len(sm & cm) / len(sm | cm)
        weighted_sum += 0.24 * m_score
        weight_total += 0.24
        if m_score > 0:
            matched_on.append("mood")

    # 3. Tempo signal (half/double-time aware)
    t_score = tempo_similarity(seed.tempo, candidate.tempo)
    if t_score is not None:
        weighted_sum += 0.16 * t_score
        weight_total += 0.16
        if t_score >= 0.55:
            matched_on.append("tempo")

    # 4. Energy & valence acoustic metadata
    if seed.energy is not None and candidate.energy is not None:
        e_score = max(0.0, 1.0 - abs(seed.energy - candidate.energy) * 1.8)
        weighted_sum += 0.12 * e_score
        weight_total += 0.12
        if e_score >= 0.65:
            matched_on.append("energy")

    if seed.valence is not None and candidate.valence is not None:
        v_score = max(0.0, 1.0 - abs(seed.valence - candidate.valence) * 1.8)
        weighted_sum += 0.08 * v_score
        weight_total += 0.08
        if v_score >= 0.65:
            matched_on.append("valence")

    # 5. Artist co-occurrence (co-listened / co-playlisted artists)
    cooc = compute_artist_cooccurrence(seed, candidate, artist_cooccurrence)
    if cooc > 0.0:
        weighted_sum += 0.22 * cooc
        weight_total += 0.22
        if cooc >= 0.35:
            matched_on.append("cooccurrence")

    # 6. Same artist mild affinity (kept modest so MMR preserves artist diversity)
    if seed.artist_id and candidate.artist_id and seed.artist_id == candidate.artist_id:
        weighted_sum += 0.10 * 0.85
        weight_total += 0.10
        matched_on.append("same_artist")

    meta_sim = (weighted_sum / weight_total) if weight_total > 0 else 0.0
    # Mild damping when metadata is very sparse so richly matching tracks win cleanly
    if weight_total > 0 and weight_total < 0.25:
        meta_sim *= 0.72

    has_embeddings = (
        bool(seed.embedding)
        and bool(candidate.embedding)
        and len(seed.embedding or []) == len(candidate.embedding or [])
    )
    if has_embeddings:
        audio_sim = cosine_similarity(seed.embedding or [], candidate.embedding or [])
        matched_on.insert(0, "audio")
        score = (0.62 * audio_sim + 0.38 * meta_sim) if weight_total > 0 else audio_sim
        return round(max(0.0, min(1.0, score)), 6), list(dict.fromkeys(matched_on)), False

    # Cold-start metadata fallback: never return zero/empty solely due to missing embeddings
    if weight_total == 0.0 or (meta_sim <= 0.05 and not matched_on):
        fallback_score = 0.15 + 0.15 * max(0.0, min(1.0, candidate.popularity))
        return round(fallback_score, 6), ["catalog_fallback"], True

    return round(max(0.0, min(1.0, meta_sim)), 6), list(dict.fromkeys(matched_on)), True


_TAG_PRIORITY = (
    "audio",
    "cooccurrence",
    "genre",
    "mood",
    "tempo",
    "adjacent_genre",
    "energy",
    "valence",
    "same_artist",
    "catalog_fallback",
)


def score_against_seed_set(
    seeds: list[TrackCandidate],
    candidate: TrackCandidate,
    artist_cooccurrence: dict[str, dict[str, float]] | None = None,
) -> tuple[float, list[str], bool]:
    """Compute similarity between a candidate and a set of seed tracks (radio / playlist).

    Blends ``0.65 * mean + 0.35 * max`` across seeds so candidates that either fit
    the overall playlist vibe OR strongly continue a single seed track rank high.
    """
    if not seeds:
        return 0.0, [], False

    scores: list[float] = []
    tags: set[str] = set()
    used_fallback = False

    for seed in seeds:
        sim, matched_on, fb = compute_track_to_track_similarity(
            seed, candidate, artist_cooccurrence=artist_cooccurrence
        )
        scores.append(sim)
        tags.update(matched_on)
        if fb:
            used_fallback = True

    mean_score = sum(scores) / len(scores)
    max_score = max(scores)
    combined = 0.65 * mean_score + 0.35 * max_score

    if len(tags) > 1 and "catalog_fallback" in tags:
        tags.discard("catalog_fallback")

    ordered_tags = [t for t in _TAG_PRIORITY if t in tags]
    for t in sorted(tags):
        if t not in ordered_tags:
            ordered_tags.append(t)

    return round(max(0.0, min(1.0, combined)), 6), ordered_tags, used_fallback


def build_seed_intent(
    seeds: list[TrackCandidate],
    base_intent: MusicIntent | None = None,
) -> MusicIntent:
    """Infer a ``MusicIntent`` from seed tracks when no explicit intent is provided."""
    if base_intent is not None:
        return base_intent
    if not seeds:
        return MusicIntent()

    energies = [s.energy for s in seeds if s.energy is not None]
    valences = [s.valence for s in seeds if s.valence is not None]

    if energies:
        mean_e = sum(energies) / len(energies)
        e_range = EnergyRange(min=max(0.0, mean_e - 0.22), max=min(1.0, mean_e + 0.22))
    else:
        e_range = EnergyRange(min=0.25, max=0.75)

    if valences:
        mean_v = sum(valences) / len(valences)
        v_range = ValenceRange(min=max(0.0, mean_v - 0.25), max=min(1.0, mean_v + 0.25))
    else:
        v_range = ValenceRange(min=0.25, max=0.80)

    genre_counts: dict[str, int] = {}
    mood_counts: dict[str, int] = {}
    for s in seeds:
        for g in canonicalize_genres(s.genres):
            genre_counts[g] = genre_counts.get(g, 0) + 1
        for m in s.moods:
            key = m.strip().lower()
            if key:
                mood_counts[key] = mood_counts.get(key, 0) + 1

    top_genres = [k for k, _ in sorted(genre_counts.items(), key=lambda x: -x[1])[:4]]
    top_moods = [k for k, _ in sorted(mood_counts.items(), key=lambda x: -x[1])[:4]]

    return MusicIntent(
        intent="contextual_discovery",
        mood=top_moods or ["balanced"],
        target_energy=e_range,
        target_valence=v_range,
        discovery_level=0.55,
        familiarity=0.45,
        desired_genres=top_genres,
        confidence=0.72,
        source="heuristic_fallback",
        model_used="seed-profiler-v1",
        summary="ادامه هوشمند بر اساس حال‌وهوای آهنگ‌های انتخابی",
    )


def candidate_from_metadata_dict(data: dict[str, Any]) -> TrackCandidate:
    """Build a ``TrackCandidate`` safely from a raw metadata dictionary."""
    raw_genres = data.get("genres") or data.get("genre_ids") or []
    raw_moods = data.get("moods") or []
    raw_tempo = data.get("tempo")
    if raw_tempo is None:
        raw_tempo = data.get("tempo_bpm")
    raw_related = data.get("related_artist_ids") or []
    raw_emb = data.get("embedding")
    return TrackCandidate(
        track_id=str(data.get("track_id") or ""),
        title=str(data.get("title") or ""),
        artist_id=str(data.get("artist_id") or ""),
        artist_name=str(data.get("artist_name") or ""),
        album_id=str(data.get("album_id") or ""),
        genres=[str(g) for g in raw_genres if g],
        moods=[str(m) for m in raw_moods if m],
        energy=float(data["energy"]) if data.get("energy") is not None else None,
        valence=float(data["valence"]) if data.get("valence") is not None else None,
        tempo=float(raw_tempo) if raw_tempo is not None else None,
        popularity=float(data["popularity"]) if data.get("popularity") is not None else 0.5,
        embedding=[float(x) for x in raw_emb] if isinstance(raw_emb, list) and raw_emb else None,
        cooccurrence_score=(
            float(data["cooccurrence_score"])
            if data.get("cooccurrence_score") is not None
            else None
        ),
        related_artist_ids=[str(a) for a in raw_related if a],
    )


def rank_metadata_candidates(
    seeds: list[TrackCandidate],
    candidates: list[TrackCandidate],
    limit: int = 20,
    exclude_track_ids: set[str] | None = None,
    genre_filter: list[str] | None = None,
    max_per_artist: int = 2,
    artist_cooccurrence: dict[str, dict[str, float]] | None = None,
) -> list[tuple[TrackCandidate, float, list[str]]]:
    """Cold-start fallback ranker returning diverse tracks even without embeddings."""
    excluded = set(exclude_track_ids or set()) | {s.track_id for s in seeds if s.track_id}
    canonical_filter = canonicalize_genres(genre_filter) if genre_filter else set()

    pool: list[tuple[TrackCandidate, float, list[str]]] = []
    for cand in candidates:
        if not cand.track_id or cand.track_id in excluded:
            continue
        if canonical_filter:
            cand_genres = canonicalize_genres(cand.genres)
            if not (cand_genres & canonical_filter):
                continue
        score, matched_on, _ = score_against_seed_set(
            seeds, cand, artist_cooccurrence=artist_cooccurrence
        )
        pool.append((cand, score, matched_on))

    # If hard genre filter removed everything, gracefully keep original unfiltered pool
    if not pool and canonical_filter:
        for cand in candidates:
            if not cand.track_id or cand.track_id in excluded:
                continue
            score, matched_on, _ = score_against_seed_set(
                seeds, cand, artist_cooccurrence=artist_cooccurrence
            )
            pool.append((cand, score, matched_on))

    pool.sort(key=lambda item: item[1], reverse=True)

    # Greedy artist-diversity selection with progressive relaxation
    selected: list[tuple[TrackCandidate, float, list[str]]] = []
    remaining = list(pool)
    artist_counts: dict[str, int] = {}

    while remaining and len(selected) < limit:
        chosen_idx = -1
        for enforce_consec, enforce_cap in ((True, True), (True, False), (False, False)):
            for idx, (cand, _, _) in enumerate(remaining):
                aid = cand.artist_id
                if aid:
                    if enforce_consec and selected and selected[-1][0].artist_id == aid:
                        continue
                    if enforce_cap and artist_counts.get(aid, 0) >= max_per_artist:
                        continue
                chosen_idx = idx
                break
            if chosen_idx >= 0:
                break
        if chosen_idx < 0:
            break
        item = remaining.pop(chosen_idx)
        selected.append(item)
        if item[0].artist_id:
            artist_counts[item[0].artist_id] = artist_counts.get(item[0].artist_id, 0) + 1

    return selected
