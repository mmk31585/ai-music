from __future__ import annotations

from dataclasses import dataclass

from app.domain.intelligence.schemas import MusicIntent, TasteProfile, TrackCandidate

# Scenario-adaptive weights: (context, taste, semantic, novelty)
STRATEGY_WEIGHTS: dict[str, tuple[float, float, float, float]] = {
    "context_aware": (0.35, 0.25, 0.25, 0.15),
    "comfort_listening": (0.25, 0.45, 0.20, 0.10),
    "mood_discovery": (0.40, 0.20, 0.25, 0.15),
    "new_music_exploration": (0.25, 0.20, 0.25, 0.30),
    "focus_session": (0.45, 0.20, 0.25, 0.10),
}


@dataclass(slots=True)
class ScoredCandidate:
    candidate: TrackCandidate
    score: float
    relevance_score: float
    taste_score: float
    context_score: float
    novelty_score: float
    category: str
    reason_code: str
    reason: str


def _range_fit(value: float | None, low: float, high: float) -> float:
    if value is None:
        return 0.55
    if low <= value <= high:
        return 1.0
    dist = (low - value) if value < low else (value - high)
    return max(0.0, 1.0 - dist * 2.2)


def _jaccard_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_context_score(track: TrackCandidate, intent: MusicIntent) -> float:
    energy_fit = _range_fit(track.energy, intent.target_energy.min, intent.target_energy.max)
    valence_fit = _range_fit(track.valence, intent.target_valence.min, intent.target_valence.max)

    track_moods = {m.lower() for m in track.moods}
    intent_moods = {m.lower() for m in intent.mood}
    mood_score = _jaccard_overlap(track_moods, intent_moods) if intent_moods else 0.5

    track_genres = {g.lower() for g in track.genres}
    intent_genres = {g.lower() for g in intent.desired_genres}
    genre_bonus = _jaccard_overlap(track_genres, intent_genres) if intent_genres else 0.5

    # Hard/soft penalties for explicit negative constraints
    avoid_set = {a.lower() for a in intent.avoid}
    penalty = 0.0
    if "very_sad" in avoid_set and track.valence is not None and track.valence < 0.30:
        penalty += 0.35
    if ("aggressive" in avoid_set or "high_intensity" in avoid_set) and track.energy is not None and track.energy > 0.78:
        penalty += 0.35
    if "vocals" in avoid_set and track.instrumentalness is not None and track.instrumentalness < 0.50:
        penalty += 0.30
    if "recently_played" in avoid_set and track.is_previously_heard:
        penalty += 0.25

    raw = 0.35 * energy_fit + 0.25 * valence_fit + 0.20 * mood_score + 0.20 * genre_bonus
    return max(0.0, min(1.0, raw - penalty))


def compute_taste_score(track: TrackCandidate, profile: TasteProfile | None) -> float:
    if profile is None or (
        not profile.preferred_genres and not profile.preferred_artists and not profile.preferred_moods
    ):
        return track.popularity * 0.6 + 0.2

    artist_score = profile.preferred_artists.get(track.artist_id, 0.0)
    genre_score = max(
        (profile.preferred_genres.get(g.lower(), 0.0) for g in track.genres),
        default=0.0,
    )
    mood_score = max(
        (profile.preferred_moods.get(m.lower(), 0.0) for m in track.moods),
        default=0.0,
    )
    return max(0.0, min(1.0, 0.45 * artist_score + 0.35 * genre_score + 0.20 * mood_score))


def compute_novelty_score(track: TrackCandidate, intent: MusicIntent) -> float:
    if track.is_previously_heard or track.is_liked:
        base = 0.15
    else:
        base = 0.85
    # Prefer less overplayed tracks slightly when discovery is high
    if intent.discovery_level >= 0.6:
        base = 0.75 * base + 0.25 * (1.0 - track.popularity)
    return max(0.0, min(1.0, base))


def score_candidates(
    candidates: list[TrackCandidate],
    intent: MusicIntent,
    profile: TasteProfile | None,
    strategy: str = "context_aware",
) -> list[ScoredCandidate]:
    w_c, w_t, w_s, w_n = STRATEGY_WEIGHTS.get(strategy, STRATEGY_WEIGHTS["context_aware"])

    # Dynamically shift taste vs novelty according to user's explicit discovery_level
    if strategy == "context_aware":
        shift = (intent.discovery_level - 0.4) * 0.25
        w_n = max(0.05, min(0.40, w_n + shift))
        w_t = max(0.10, min(0.45, w_t - shift * 0.6))
        total = w_c + w_t + w_s + w_n
        w_c, w_t, w_s, w_n = w_c / total, w_t / total, w_s / total, w_n / total

    scored: list[ScoredCandidate] = []
    for track in candidates:
        c_score = compute_context_score(track, intent)
        t_score = compute_taste_score(track, profile)
        n_score = compute_novelty_score(track, intent)
        # Semantic relevance blends context compatibility and popularity signal until pgvector embeddings exist
        s_score = 0.70 * c_score + 0.30 * track.popularity
        final = w_c * c_score + w_t * t_score + w_s * s_score + w_n * n_score

        if t_score >= 0.55 and track.is_previously_heard:
            category = "familiar"
            reason_code = "CONTEXT_AND_TASTE_MATCH"
            reason = "هم‌خوان با سلیقه و حال‌وهوای فعلی شما"
        elif c_score >= 0.55 and n_score >= 0.65 and t_score < 0.35:
            category = "unexpected"
            reason_code = "UNEXPECTED_CONTEXT_MATCH"
            reason = "انتخابی متفاوت اما هماهنگ با نیاز فعلی شما"
        else:
            category = "discovery"
            reason_code = "DISCOVERY_SIMILAR_SOUND"
            reason = "آهنگ تازه نزدیک به فضای موردعلاقه شما"

        scored.append(
            ScoredCandidate(
                candidate=track,
                score=round(final, 4),
                relevance_score=round(s_score, 4),
                taste_score=round(t_score, 4),
                context_score=round(c_score, 4),
                novelty_score=round(n_score, 4),
                category=category,
                reason_code=reason_code,
                reason=reason,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored
