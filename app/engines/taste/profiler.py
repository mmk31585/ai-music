from __future__ import annotations

import math
from datetime import UTC, datetime

from app.domain.intelligence.schemas import ListeningEvent, TasteProfile

EVENT_WEIGHTS: dict[str, float] = {
    "like": 4.0,
    "unlike": -2.0,
    "add_to_playlist": 3.0,
    "replay": 2.0,
    "completed": 1.0,
    "long_listening": 0.5,
    "started": 0.1,
    "skip": -0.3,
    "early_skip": -1.0,
    "dislike": -4.0,
}

# Half-life of ~45 days (lambda = ln(2)/45 ≈ 0.0154 per day)
DEFAULT_DECAY_LAMBDA_PER_DAY = 0.0154


def build_taste_profile(
    user_id: str,
    events: list[ListeningEvent],
    existing: TasteProfile | None = None,
    now: datetime | None = None,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA_PER_DAY,
) -> TasteProfile:
    """Compute a user's long-term taste profile using exponential time decay.

    Preference(u, x) = sum(w_i * exp(-lambda * delta_days_i))
    """
    ref_time = now or datetime.now(UTC)
    genre_scores: dict[str, float] = {}
    artist_scores: dict[str, float] = {}
    mood_scores: dict[str, float] = {}
    track_skip_scores: dict[str, float] = {}
    artist_skip_scores: dict[str, float] = {}
    artist_positive_events: dict[str, int] = {}
    artist_explicit_events: dict[str, int] = {}
    artist_repeat_raw: dict[str, float] = {}
    energy_weighted = 0.0
    energy_weight_sum = 0.0
    valence_weighted = 0.0
    valence_weight_sum = 0.0

    for evt in events:
        base_weight = EVENT_WEIGHTS.get(evt.event_type, 0.0)
        if base_weight == 0.0:
            continue
        evt_time = evt.occurred_at or ref_time
        if evt_time.tzinfo is None:
            evt_time = evt_time.replace(tzinfo=UTC)
        delta_days = max(0.0, (ref_time - evt_time).total_seconds() / 86400.0)
        decayed = base_weight * math.exp(-decay_lambda * delta_days)

        if evt.event_type in ("skip", "early_skip", "dislike"):
            skip_mag = abs(decayed)
            track_skip_scores[evt.track_id] = track_skip_scores.get(evt.track_id, 0.0) + skip_mag
            if evt.artist_id:
                artist_skip_scores[evt.artist_id] = (
                    artist_skip_scores.get(evt.artist_id, 0.0) + skip_mag
                )
        elif evt.artist_id and evt.event_type != "unlike":
            artist_positive_events[evt.artist_id] = (
                artist_positive_events.get(evt.artist_id, 0) + 1
            )
            if evt.event_type in ("like", "add_to_playlist", "replay"):
                artist_explicit_events[evt.artist_id] = (
                    artist_explicit_events.get(evt.artist_id, 0) + 1
                )
                artist_repeat_raw[evt.artist_id] = (
                    artist_repeat_raw.get(evt.artist_id, 0.0) + decayed
                )

        if evt.artist_id:
            artist_scores[evt.artist_id] = artist_scores.get(evt.artist_id, 0.0) + decayed
        for g in evt.genres:
            key = g.strip().lower()
            if key:
                genre_scores[key] = genre_scores.get(key, 0.0) + decayed
        for m in evt.moods:
            key = m.strip().lower()
            if key:
                mood_scores[key] = mood_scores.get(key, 0.0) + decayed

        if decayed > 0:
            if evt.energy is not None:
                energy_weighted += evt.energy * decayed
                energy_weight_sum += decayed
            if evt.valence is not None:
                valence_weighted += evt.valence * decayed
                valence_weight_sum += decayed

    def _normalize_positive(scores: dict[str, float]) -> dict[str, float]:
        pos = {k: v for k, v in scores.items() if v > 0}
        if not pos:
            return {}
        peak = max(pos.values())
        return {k: round(v / peak, 4) for k, v in sorted(pos.items(), key=lambda x: -x[1])[:40]}

    def _normalize_bounded(scores: dict[str, float], scale: float = 1.0) -> dict[str, float]:
        pos = {k: v for k, v in scores.items() if v > 0}
        if not pos:
            return {}
        return {
            k: round(min(1.0, v / scale), 4)
            for k, v in sorted(pos.items(), key=lambda x: -x[1])[:60]
        }

    # Distinguish repeat affinity vs accidental/one-off passive listens
    repeat_artists_raw: dict[str, float] = {}
    one_off_artists_raw: dict[str, float] = {}
    for artist_id, pos_count in artist_positive_events.items():
        explicit_count = artist_explicit_events.get(artist_id, 0)
        if explicit_count >= 1 or pos_count >= 2:
            repeat_artists_raw[artist_id] = max(
                artist_repeat_raw.get(artist_id, 0.0),
                artist_scores.get(artist_id, 0.0),
            )
        elif pos_count == 1 and artist_scores.get(artist_id, 0.0) > 0:
            one_off_artists_raw[artist_id] = artist_scores[artist_id]

    avg_energy = (
        round(energy_weighted / energy_weight_sum, 3)
        if energy_weight_sum > 0
        else (existing.avg_energy if existing else 0.55)
    )
    avg_valence = (
        round(valence_weighted / valence_weight_sum, 3)
        if valence_weight_sum > 0
        else (existing.avg_valence if existing else 0.55)
    )

    confidence = round(min(1.0, len(events) / 30.0), 3)
    discovery_pref = existing.discovery_preference if existing else 0.4
    familiarity_pref = round(1.0 - discovery_pref, 3)

    return TasteProfile(
        user_id=user_id,
        profile_version=(existing.profile_version + 1) if existing else 1,
        preferred_genres=_normalize_positive(genre_scores),
        preferred_artists=_normalize_positive(artist_scores),
        preferred_moods=_normalize_positive(mood_scores),
        skipped_tracks=_normalize_bounded(track_skip_scores, scale=2.0),
        skipped_artists=_normalize_bounded(artist_skip_scores, scale=3.0),
        repeat_artists=_normalize_positive(repeat_artists_raw),
        one_off_artists=_normalize_positive(one_off_artists_raw),
        avg_energy=avg_energy,
        avg_valence=avg_valence,
        discovery_preference=discovery_pref,
        familiarity_preference=familiarity_pref,
        confidence=confidence,
        updated_at=ref_time,
    )
