from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from app.domain.intelligence.schemas import MusicIntent, TasteProfile, TimeOfDay, TrackCandidate
from app.engines.recommendation.continuation import (
    ADJACENT_GENRES,
    canonicalize_genres,
    genre_affinity,
    score_against_seed_set,
)

# Scenario-adaptive weights: (context, taste, semantic, novelty)
STRATEGY_WEIGHTS: dict[str, tuple[float, float, float, float]] = {
    "context_aware": (0.35, 0.25, 0.25, 0.15),
    "comfort_listening": (0.25, 0.45, 0.20, 0.10),
    "mood_discovery": (0.40, 0.20, 0.25, 0.15),
    "new_music_exploration": (0.25, 0.20, 0.25, 0.30),
    "focus_session": (0.45, 0.20, 0.25, 0.10),
}

# Time-of-day profiles: (energy_range, valence_range, moods, fa_reason_code, fa_reason)
TIME_OF_DAY_PROFILES: dict[
    str, tuple[tuple[float, float], tuple[float, float], set[str], str, str]
] = {
    "morning": (
        (0.50, 0.85),
        (0.55, 0.90),
        {"uplifting", "fresh", "energetic", "bright", "hopeful", "optimistic", "happy"},
        "TIME_OF_DAY_MORNING",
        "مناسب شروع پرانرژی صبح",
    ),
    "afternoon": (
        (0.45, 0.80),
        (0.45, 0.80),
        {"focused", "balanced", "groovy", "upbeat", "energetic", "productive"},
        "TIME_OF_DAY_AFTERNOON",
        "مناسب حال‌وهوای بعدازظهر",
    ),
    "evening": (
        (0.30, 0.65),
        (0.35, 0.72),
        {"relaxed", "warm", "nostalgic", "chill", "mellow", "acoustic", "romantic"},
        "TIME_OF_DAY_EVENING",
        "مناسب آرامش عصرگاهی",
    ),
    "night": (
        (0.12, 0.48),
        (0.20, 0.62),
        {
            "calm",
            "atmospheric",
            "dreamy",
            "ambient",
            "melancholic",
            "late_night",
            "nocturnal",
            "cinematic",
            "relaxed",
        },
        "TIME_OF_DAY_NIGHT",
        "مناسب حال‌وهوای شبانه",
    ),
}

# Adjacent genre graph is imported from continuation.py for single source of truth

GENRE_FA_LABELS: dict[str, str] = {
    "pop": "پاپ",
    "persian-pop": "پاپ ایرانی",
    "indie": "ایندی",
    "alternative": "آلترناتیو",
    "rock": "راک",
    "electronic": "الکترونیک",
    "ambient": "امبینت",
    "downtempo": "داون‌تمپو",
    "traditional": "سنتی",
    "sonnati": "سنتی",
    "persian-classical": "کلاسیک ایرانی",
    "fusion": "تلفیقی",
    "hip-hop": "هیپ‌هاپ",
    "rap": "رپ",
    "jazz": "جز",
    "classical": "کلاسیک",
    "neoclassical": "نئوکلاسیک",
    "lo-fi": "لوفای",
    "r&b": "آراندبی",
    "soul": "سول",
    "folk": "فولک",
    "acoustic": "آکوستیک",
    "blues": "بلوز",
    "metal": "متال",
    "world": "موسیقی ملل",
}

# Freshness half-life of 30 days: ln(2) / 30 ≈ 0.023105
FRESHNESS_DECAY_30D = math.log(2) / 30.0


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
    freshness_score: float = 0.0
    repeat_affinity_score: float = 0.0
    skip_penalty: float = 0.0
    time_of_day_score: float = 0.0
    is_adjacent_exploration: bool = False
    matched_on: list[str] | None = None
    seed_similarity_score: float | None = None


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


def is_adjacent_genre(track_genres: list[str], seed_genres: set[str]) -> bool:
    """Return True when the track belongs to a genre adjacent to (not duplicating) seed_genres."""
    if not track_genres or not seed_genres:
        return False
    tg = canonicalize_genres(track_genres)
    sg = canonicalize_genres(seed_genres)
    if not tg or not sg or (tg & sg):
        return False
    adjacent: set[str] = set()
    for g in sg:
        adjacent.update(ADJACENT_GENRES.get(g, set()))
    return bool(tg & adjacent)


def _is_default_intent(intent: MusicIntent) -> bool:
    return (
        intent.intent == "contextual_discovery"
        and not intent.activity
        and not intent.mood
        and not intent.desired_genres
    )


def compute_time_of_day_score(track: TrackCandidate, time_of_day: TimeOfDay | None) -> float:
    """Score how well a track's mood, energy, and valence fit the requested time of day."""
    if not time_of_day or time_of_day not in TIME_OF_DAY_PROFILES:
        return 0.5
    energy_rng, valence_rng, target_moods, _, _ = TIME_OF_DAY_PROFILES[time_of_day]
    energy_fit = _range_fit(track.energy, energy_rng[0], energy_rng[1])
    valence_fit = _range_fit(track.valence, valence_rng[0], valence_rng[1])

    track_moods = {m.lower() for m in track.moods}
    if track_moods:
        overlap = len(track_moods & target_moods)
        mood_fit = min(1.0, overlap / max(1, min(len(track_moods), 2)))
    else:
        mood_fit = 0.45

    return max(0.0, min(1.0, 0.35 * energy_fit + 0.25 * valence_fit + 0.40 * mood_fit))


def compute_context_score(
    track: TrackCandidate,
    intent: MusicIntent,
    time_of_day: TimeOfDay | None = None,
) -> float:
    energy_fit = _range_fit(track.energy, intent.target_energy.min, intent.target_energy.max)
    valence_fit = _range_fit(track.valence, intent.target_valence.min, intent.target_valence.max)

    track_moods = {m.lower() for m in track.moods}
    intent_moods = {m.lower() for m in intent.mood}
    mood_score = _jaccard_overlap(track_moods, intent_moods) if intent_moods else 0.5

    if intent.desired_genres:
        genre_bonus, _ = genre_affinity(track.genres, intent.desired_genres)
    else:
        genre_bonus = 0.5

    # Hard/soft penalties for explicit negative constraints
    avoid_set = {a.lower() for a in intent.avoid}
    penalty = 0.0
    if "very_sad" in avoid_set and track.valence is not None and track.valence < 0.30:
        penalty += 0.35
    if (
        ("aggressive" in avoid_set or "high_intensity" in avoid_set)
        and track.energy is not None
        and track.energy > 0.78
    ):
        penalty += 0.35
    if (
        "vocals" in avoid_set
        and track.instrumentalness is not None
        and track.instrumentalness < 0.50
    ):
        penalty += 0.30
    if "recently_played" in avoid_set and track.is_previously_heard:
        penalty += 0.25

    base_intent = 0.35 * energy_fit + 0.25 * valence_fit + 0.20 * mood_score + 0.20 * genre_bonus

    effective_tod = time_of_day or intent.time_of_day
    if effective_tod and effective_tod in TIME_OF_DAY_PROFILES:
        tod_score = compute_time_of_day_score(track, effective_tod)
        if _is_default_intent(intent):
            raw = 0.35 * base_intent + 0.65 * tod_score
        else:
            raw = 0.70 * base_intent + 0.30 * tod_score
    else:
        raw = base_intent

    return max(0.0, min(1.0, raw - penalty))


def compute_repeat_affinity(track: TrackCandidate, profile: TasteProfile | None) -> float:
    """Measure genuine repeat affinity vs weak one-off accidental plays."""
    artist_repeat = profile.repeat_artists.get(track.artist_id, 0.0) if profile else 0.0
    artist_one_off = (
        profile.one_off_artists.get(track.artist_id, 0.0)
        if profile and track.artist_id not in profile.repeat_artists
        else 0.0
    )

    if track.is_liked:
        base = 0.78 + min(0.22, 0.12 * math.log1p(track.repeat_count + track.play_count))
    elif track.repeat_count >= 1 or track.play_count >= 3:
        base = min(1.0, 0.58 + 0.20 * math.log1p(track.repeat_count + max(0, track.play_count - 1)))
    elif track.play_count == 2:
        base = 0.52
    elif track.play_count == 1:
        # Single unliked, un-replayed listen: resist overfitting to one-off plays
        base = 0.12
    elif track.is_previously_heard:
        # Legacy callers without play_count metadata
        base = 0.48
    else:
        base = 0.0

    if artist_repeat > 0.0:
        base = max(base, 0.45 * artist_repeat) + 0.18 * artist_repeat
    elif artist_one_off > 0.0 and not track.is_liked and track.repeat_count == 0:
        base *= 0.45

    return max(0.0, min(1.0, base))


def compute_taste_score(track: TrackCandidate, profile: TasteProfile | None) -> float:
    if profile is None or (
        not profile.preferred_genres
        and not profile.preferred_artists
        and not profile.preferred_moods
    ):
        return track.popularity * 0.6 + 0.2

    artist_score = profile.preferred_artists.get(track.artist_id, 0.0)
    # Dampen artists that only have a single passive one-off listen
    is_one_off_only = (
        (
            track.artist_id in profile.one_off_artists
            and track.artist_id not in profile.repeat_artists
        )
        or (track.play_count == 1 and track.repeat_count == 0 and not track.is_liked)
    )
    if is_one_off_only and not track.is_liked and track.repeat_count == 0:
        artist_score *= 0.40
    elif track.artist_id in profile.repeat_artists:
        artist_score = min(1.0, artist_score + 0.15 * profile.repeat_artists[track.artist_id])

    genre_score = max(
        (profile.preferred_genres.get(g.lower(), 0.0) for g in track.genres),
        default=0.0,
    )
    mood_score = max(
        (profile.preferred_moods.get(m.lower(), 0.0) for m in track.moods),
        default=0.0,
    )
    base = 0.45 * artist_score + 0.35 * genre_score + 0.20 * mood_score
    # Resist letting a one-off listen dominate taste score overall
    if (
        track.play_count == 1
        and track.repeat_count == 0
        and not track.is_liked
        and track.artist_id not in profile.repeat_artists
    ):
        base *= 0.72
    return max(0.0, min(1.0, base))


def compute_freshness_score(track: TrackCandidate, now: datetime | None = None) -> float:
    """Boost recent releases within 30 days with smooth exponential decay."""
    age_days: float | None = None
    if track.days_since_release is not None:
        age_days = max(0.0, track.days_since_release)
    elif track.release_date is not None:
        ref_time = now or datetime.now(UTC)
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=UTC)
        rel = track.release_date
        if rel.tzinfo is None:
            rel = rel.replace(tzinfo=UTC)
        age_days = max(0.0, (ref_time - rel).total_seconds() / 86400.0)

    if age_days is None:
        return 0.0
    if age_days <= 30.0:
        # 1.0 on release day, ~0.50 at day 30
        return max(0.0, min(1.0, math.exp(-FRESHNESS_DECAY_30D * age_days)))
    # Faster tail decay after 30 days
    return max(0.0, 0.50 * math.exp(-0.02 * (age_days - 30.0)))


def compute_skip_penalty(track: TrackCandidate, profile: TasteProfile | None) -> float:
    """Strong penalty for explicitly skipped tracks and repeatedly skipped artists."""
    penalty = 0.0
    if track.is_skipped:
        penalty += 0.45
    if track.skip_count > 0:
        penalty += min(0.65, 0.28 + 0.18 * track.skip_count)
    if track.artist_skip_count > 0:
        penalty += min(0.45, 0.15 * track.artist_skip_count)

    if profile is not None:
        if track.track_id in profile.skipped_tracks:
            penalty += 0.50 * profile.skipped_tracks[track.track_id]
        if track.artist_id in profile.skipped_artists:
            penalty += 0.35 * profile.skipped_artists[track.artist_id]

    return max(0.0, min(0.85, penalty))


def compute_novelty_score(track: TrackCandidate, intent: MusicIntent) -> float:
    if track.is_previously_heard or track.is_liked or track.play_count >= 2:
        base = 0.15
    elif track.play_count == 1:
        base = 0.40
    else:
        base = 0.85
    # Prefer less overplayed tracks slightly when discovery is high
    if intent.discovery_level >= 0.6:
        base = 0.75 * base + 0.25 * (1.0 - track.popularity)
    return max(0.0, min(1.0, base))


def _build_explanation(
    track: TrackCandidate,
    profile: TasteProfile | None,
    effective_tod: TimeOfDay | None,
    c_score: float,
    t_score: float,
    n_score: float,
    tod_score: float,
    freshness: float,
    repeat_affinity: float,
    skip_pen: float,
    is_adjacent: bool,
) -> tuple[str, str, str]:
    """Return (category, reason_code, natural_persian_reason)."""
    if skip_pen >= 0.35:
        return ("discovery", "SKIP_SUPPRESSED_FALLBACK", "گزینه جایگزین از آرشیو موجود")

    is_familiar = (
        (t_score >= 0.55 and (track.is_previously_heard or repeat_affinity >= 0.50))
        or (track.is_liked and t_score >= 0.40)
    )
    is_unexpected = (
        (is_adjacent and n_score >= 0.60 and c_score >= 0.45)
        or (c_score >= 0.55 and n_score >= 0.65 and t_score < 0.35)
    )

    if is_familiar:
        category = "familiar"
    elif is_unexpected:
        category = "unexpected"
    else:
        category = "discovery"

    # Strong time-of-day alignment gets explicit natural Persian copy
    if effective_tod and effective_tod in TIME_OF_DAY_PROFILES and tod_score >= 0.70:
        _, _, _, tod_code, tod_reason = TIME_OF_DAY_PROFILES[effective_tod]
        return (category, tod_code, tod_reason)

    # Artist affinity (only when genuine preference/repeat, never one-off)
    artist_pref = profile.preferred_artists.get(track.artist_id, 0.0) if profile else 0.0
    is_one_off = (
        track.play_count == 1 and track.repeat_count == 0 and not track.is_liked
    ) or (
        profile is not None
        and track.artist_id in profile.one_off_artists
        and track.artist_id not in profile.repeat_artists
    )
    if (
        track.artist_name
        and not is_one_off
        and (artist_pref >= 0.55 or repeat_affinity >= 0.65)
    ):
        return (category, "ARTIST_AFFINITY", f"بر اساس علاقه شما به {track.artist_name}")

    # Collaborative signal from similar listeners
    if track.is_collaborative_hit or (
        track.collaborative_score is not None and track.collaborative_score >= 0.65
    ):
        return (category, "COLLABORATIVE_POPULAR", "محبوب بین شنوندگان مشابه شما")

    # Recent release within 30 days
    if freshness >= 0.50 and c_score >= 0.45:
        return (category, "FRESH_RELEASE", "انتشار تازه هم‌خوان با سلیقه شما")

    # Exploration outside habitual filter bubble
    if category == "unexpected":
        return ("unexpected", "EXPLORATION_OUTSIDE_HABIT", "کشف تازه بیرون از عادت")

    # Genre affinity when profile matches track genre clearly
    if profile and profile.preferred_genres and track.genres and not is_one_off:
        best_genre = max(
            track.genres,
            key=lambda g: profile.preferred_genres.get(g.lower(), 0.0),
        )
        if profile.preferred_genres.get(best_genre.lower(), 0.0) >= 0.60:
            genre_label = GENRE_FA_LABELS.get(best_genre.lower(), best_genre)
            return (category, "GENRE_AFFINITY", f"بر اساس علاقه شما به سبک {genre_label}")

    if category == "familiar":
        return ("familiar", "CONTEXT_AND_TASTE_MATCH", "هم‌خوان با سلیقه و حال‌وهوای فعلی شما")
    return ("discovery", "DISCOVERY_SIMILAR_SOUND", "آهنگ تازه نزدیک به فضای موردعلاقه شما")


def score_candidates(
    candidates: list[TrackCandidate],
    intent: MusicIntent,
    profile: TasteProfile | None,
    strategy: str = "context_aware",
    time_of_day: TimeOfDay | None = None,
    now: datetime | None = None,
    seed_tracks: list[TrackCandidate] | None = None,
    artist_cooccurrence: dict[str, dict[str, float]] | None = None,
    mode: str = "standard",
) -> list[ScoredCandidate]:
    w_c, w_t, w_s, w_n = STRATEGY_WEIGHTS.get(strategy, STRATEGY_WEIGHTS["context_aware"])

    # Dynamically shift taste vs novelty according to user's explicit discovery_level
    if strategy == "context_aware":
        shift = (intent.discovery_level - 0.4) * 0.25
        w_n = max(0.05, min(0.40, w_n + shift))
        w_t = max(0.10, min(0.45, w_t - shift * 0.6))
        total = w_c + w_t + w_s + w_n
        w_c, w_t, w_s, w_n = w_c / total, w_t / total, w_s / total, w_n / total

    effective_tod = time_of_day or intent.time_of_day
    seed_genres = (
        canonicalize_genres(profile.preferred_genres.keys())
        if profile and profile.preferred_genres
        else canonicalize_genres(intent.desired_genres)
    )
    if seed_tracks:
        for st in seed_tracks:
            seed_genres.update(canonicalize_genres(st.genres))

    freshness_weight = 0.14 if strategy in ("new_music_exploration", "mood_discovery") else 0.10
    repeat_weight = 0.12 if strategy == "comfort_listening" else 0.08

    scored: list[ScoredCandidate] = []
    for track in candidates:
        c_score = compute_context_score(track, intent, time_of_day=effective_tod)
        tod_score = compute_time_of_day_score(track, effective_tod) if effective_tod else 0.0
        t_score = compute_taste_score(track, profile)
        n_score = compute_novelty_score(track, intent)
        freshness = compute_freshness_score(track, now=now)
        repeat_affinity = compute_repeat_affinity(track, profile)
        skip_pen = compute_skip_penalty(track, profile)

        seed_sim: float | None = None
        matched_on: list[str] = []
        used_seed_fallback = False
        if seed_tracks:
            seed_sim, matched_on, used_seed_fallback = score_against_seed_set(
                seed_tracks,
                track,
                artist_cooccurrence=artist_cooccurrence,
            )

        # Semantic relevance blends context compatibility, popularity, collaborative signal,
        # and (when seeds are provided) cold-start-safe seed similarity.
        collab = track.collaborative_score if track.collaborative_score is not None else (
            0.78 if track.is_collaborative_hit else None
        )
        if collab is not None:
            s_score = 0.55 * c_score + 0.20 * track.popularity + 0.25 * collab
        else:
            s_score = 0.70 * c_score + 0.30 * track.popularity

        if seed_sim is not None:
            s_score = 0.65 * seed_sim + 0.35 * s_score
            if mode == "playlist_completion":
                raw_final = (
                    0.58 * seed_sim
                    + 0.15 * c_score
                    + 0.10 * t_score
                    + 0.09 * n_score
                    + 0.08 * freshness
                )
            elif mode == "radio":
                raw_final = (
                    0.52 * seed_sim
                    + 0.16 * c_score
                    + 0.14 * t_score
                    + 0.12 * n_score
                    + 0.06 * freshness
                )
            else:
                base_raw = (
                    w_c * c_score
                    + w_t * t_score
                    + w_s * s_score
                    + w_n * n_score
                    + freshness_weight * freshness
                    + repeat_weight * repeat_affinity
                )
                raw_final = 0.42 * seed_sim + 0.58 * base_raw
        else:
            raw_final = (
                w_c * c_score
                + w_t * t_score
                + w_s * s_score
                + w_n * n_score
                + freshness_weight * freshness
                + repeat_weight * repeat_affinity
            )
        final = max(0.0, min(1.0, raw_final - skip_pen))

        is_adjacent = is_adjacent_genre(track.genres, seed_genres)
        category, reason_code, reason = _build_explanation(
            track=track,
            profile=profile,
            effective_tod=effective_tod,
            c_score=c_score,
            t_score=t_score,
            n_score=n_score,
            tod_score=tod_score,
            freshness=freshness,
            repeat_affinity=repeat_affinity,
            skip_pen=skip_pen,
            is_adjacent=is_adjacent,
        )

        if seed_sim is not None and skip_pen < 0.35:
            if "cooccurrence" in matched_on:
                reason_code = "ARTIST_COOCCURRENCE"
                reason = "مرتبط با هنرمندان انتخابی در سلیقه شنوندگان"
            elif "audio" in matched_on:
                reason_code = (
                    "PLAYLIST_AUDIO_MATCH" if mode == "playlist_completion" else "RADIO_AUDIO_MATCH"
                )
                reason = (
                    "هم‌خوان با بافت صوتی پلی‌لیست شما"
                    if mode == "playlist_completion"
                    else "هم‌خوان با فضای صوتی آهنگ شروع"
                )
            elif used_seed_fallback and "catalog_fallback" not in matched_on:
                reason_code = (
                    "PLAYLIST_METADATA_MATCH"
                    if mode == "playlist_completion"
                    else "RADIO_METADATA_MATCH"
                )
                reason = (
                    "نزدیک به سبک و ریتم پلی‌لیست شما"
                    if mode == "playlist_completion"
                    else "پیشنهاد مشابه بر اساس سبک و حال‌وهوا"
                )
            elif used_seed_fallback:
                reason_code = "COLD_START_CATALOG_FALLBACK"
                reason = "گزینه تازه برای ادامه بدون وقفه پخش"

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
                freshness_score=round(freshness, 4),
                repeat_affinity_score=round(repeat_affinity, 4),
                skip_penalty=round(skip_pen, 4),
                time_of_day_score=round(tod_score, 4),
                is_adjacent_exploration=is_adjacent,
                matched_on=matched_on,
                seed_similarity_score=round(seed_sim, 4) if seed_sim is not None else None,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored
