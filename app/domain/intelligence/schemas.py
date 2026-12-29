from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class EnergyRange(BaseModel):
    min: float = Field(default=0.3, ge=0.0, le=1.0)
    max: float = Field(default=0.7, ge=0.0, le=1.0)

    @property
    def midpoint(self) -> float:
        return (self.min + self.max) / 2.0


class ValenceRange(BaseModel):
    min: float = Field(default=0.3, ge=0.0, le=1.0)
    max: float = Field(default=0.75, ge=0.0, le=1.0)

    @property
    def midpoint(self) -> float:
        return (self.min + self.max) / 2.0


TimeOfDay = Literal["morning", "afternoon", "evening", "night"]


class MusicIntent(BaseModel):
    """Structured representation of what the user needs RIGHT NOW."""

    intent: str = "contextual_discovery"
    activity: str | None = None
    mood: list[str] = Field(default_factory=list)
    target_energy: EnergyRange = Field(default_factory=EnergyRange)
    target_valence: ValenceRange = Field(default_factory=ValenceRange)
    discovery_level: float = Field(default=0.4, ge=0.0, le=1.0)
    familiarity: float = Field(default=0.6, ge=0.0, le=1.0)
    avoid: list[str] = Field(default_factory=list)
    desired_genres: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    source: Literal["llm", "heuristic_fallback", "manual"] = "heuristic_fallback"
    model_used: str = "heuristic-v1"
    summary: str = ""
    time_of_day: TimeOfDay | None = None
    language_hint: str | None = None
    matched_signals: list[str] = Field(default_factory=list)


class ContextParseRequest(BaseModel):
    user_id: str
    session_id: str = "default"
    message: str = Field(..., min_length=1, max_length=1000)
    language: str = "fa"
    time_of_day: TimeOfDay | None = None


class ContextSession(BaseModel):
    """Ephemeral session context — NEVER overwrites long-term taste."""

    context_id: str
    user_id: str
    session_id: str
    message: str = ""
    intent: str = "contextual_discovery"
    activity: str | None = None
    mood: list[str] = Field(default_factory=list)
    target_energy: EnergyRange = Field(default_factory=EnergyRange)
    target_valence: ValenceRange = Field(default_factory=ValenceRange)
    discovery_level: float = Field(default=0.4, ge=0.0, le=1.0)
    familiarity: float = Field(default=0.6, ge=0.0, le=1.0)
    avoid: list[str] = Field(default_factory=list)
    desired_genres: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    source: str = "heuristic_fallback"
    model_used: str = "heuristic-v1"
    summary: str = ""
    time_of_day: TimeOfDay | None = None
    language_hint: str | None = None
    matched_signals: list[str] = Field(default_factory=list)
    expires_at: datetime


class ContextPatchRequest(BaseModel):
    activity: str | None = None
    mood: list[str] | None = None
    target_energy: EnergyRange | None = None
    target_valence: ValenceRange | None = None
    discovery_level: float | None = Field(default=None, ge=0.0, le=1.0)
    familiarity: float | None = Field(default=None, ge=0.0, le=1.0)
    add_avoid: list[str] = Field(default_factory=list)
    remove_avoid: list[str] = Field(default_factory=list)
    desired_genres: list[str] | None = None
    time_of_day: TimeOfDay | None = None


class ListeningEvent(BaseModel):
    event_id: str
    user_id: str
    track_id: str
    event_type: Literal[
        "like",
        "unlike",
        "add_to_playlist",
        "replay",
        "completed",
        "long_listening",
        "early_skip",
        "skip",
        "dislike",
        "started",
    ]
    artist_id: str | None = None
    genres: list[str] = Field(default_factory=list)
    moods: list[str] = Field(default_factory=list)
    energy: float | None = None
    valence: float | None = None
    position_seconds: int | None = None
    duration_seconds: int | None = None
    source: str | None = None
    occurred_at: datetime | None = None


class TasteProfile(BaseModel):
    """Long-term user preference profile with exponential time decay."""

    user_id: str
    profile_version: int = 1
    preferred_genres: dict[str, float] = Field(default_factory=dict)
    preferred_artists: dict[str, float] = Field(default_factory=dict)
    preferred_moods: dict[str, float] = Field(default_factory=dict)
    skipped_tracks: dict[str, float] = Field(default_factory=dict)
    skipped_artists: dict[str, float] = Field(default_factory=dict)
    repeat_artists: dict[str, float] = Field(default_factory=dict)
    one_off_artists: dict[str, float] = Field(default_factory=dict)
    avg_energy: float = 0.55
    avg_valence: float = 0.55
    discovery_preference: float = 0.4
    familiarity_preference: float = 0.6
    confidence: float = 0.0
    updated_at: datetime


class TrackCandidate(BaseModel):
    """Track metadata & optional acoustic features passed from Go backend or DB."""

    track_id: str
    title: str = ""
    artist_id: str = ""
    artist_name: str = ""
    album_id: str = ""
    genres: list[str] = Field(default_factory=list)
    moods: list[str] = Field(default_factory=list)
    energy: float | None = Field(default=None, ge=0.0, le=1.0)
    valence: float | None = Field(default=None, ge=0.0, le=1.0)
    danceability: float | None = Field(default=None, ge=0.0, le=1.0)
    acousticness: float | None = Field(default=None, ge=0.0, le=1.0)
    instrumentalness: float | None = Field(default=None, ge=0.0, le=1.0)
    tempo: float | None = None
    popularity: float = Field(default=0.5, ge=0.0, le=1.0)
    is_previously_heard: bool = False
    is_liked: bool = False
    language: str | None = None
    embedding: list[float] | None = None
    release_date: datetime | None = None
    days_since_release: float | None = Field(default=None, ge=0.0)
    play_count: int = Field(default=0, ge=0)
    repeat_count: int = Field(default=0, ge=0)
    skip_count: int = Field(default=0, ge=0)
    artist_skip_count: int = Field(default=0, ge=0)
    is_skipped: bool = False
    is_collaborative_hit: bool = False
    collaborative_score: float | None = Field(default=None, ge=0.0, le=1.0)
    cooccurrence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    related_artist_ids: list[str] = Field(default_factory=list)


class RecommendationRequest(BaseModel):
    user_id: str
    session_id: str = "default"
    context_id: str | None = None
    context: MusicIntent | None = None
    message: str | None = None
    taste_profile: TasteProfile | None = None
    candidates: list[TrackCandidate] = Field(default_factory=list)
    exclude_track_ids: list[str] = Field(default_factory=list)
    strategy: Literal[
        "context_aware",
        "comfort_listening",
        "mood_discovery",
        "new_music_exploration",
        "focus_session",
    ] = "context_aware"
    limit: int = Field(default=20, ge=1, le=100)
    max_per_artist: int = Field(default=2, ge=1, le=10)
    max_per_album: int = Field(default=2, ge=1, le=10)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    time_of_day: TimeOfDay | None = None
    exploration_ratio: float | None = Field(default=None, ge=0.0, le=0.5)
    now: datetime | None = None
    seed_tracks: list[TrackCandidate] = Field(default_factory=list)
    artist_cooccurrence: dict[str, dict[str, float]] = Field(default_factory=dict)
    mode: Literal["standard", "radio", "playlist_completion"] = "standard"


class ContinuationRequest(BaseModel):
    """Request payload for radio seed continuation or smart playlist completion."""

    user_id: str = "anonymous"
    session_id: str = "default"
    context_id: str | None = None
    context: MusicIntent | None = None
    message: str | None = None
    taste_profile: TasteProfile | None = None
    seed_tracks: list[TrackCandidate] = Field(default_factory=list)
    candidates: list[TrackCandidate] = Field(default_factory=list)
    exclude_track_ids: list[str] = Field(default_factory=list)
    artist_cooccurrence: dict[str, dict[str, float]] = Field(default_factory=dict)
    limit: int = Field(default=20, ge=1, le=100)
    max_per_artist: int = Field(default=2, ge=1, le=10)
    max_per_album: int = Field(default=2, ge=1, le=10)
    mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    time_of_day: TimeOfDay | None = None
    exploration_ratio: float | None = Field(default=None, ge=0.0, le=0.5)
    now: datetime | None = None


class RecommendationAdjustments(BaseModel):
    novelty: float | None = Field(default=None, ge=0.0, le=1.0)
    energy_direction: Literal["higher", "lower", "neutral"] = "neutral"
    avoid_recently_recommended: bool = True
    add_avoid: list[str] = Field(default_factory=list)


class RecommendationRefreshRequest(BaseModel):
    recommendation_id: str
    user_id: str
    context_id: str | None = None
    adjustments: RecommendationAdjustments = Field(default_factory=RecommendationAdjustments)
    candidates: list[TrackCandidate] = Field(default_factory=list)
    exclude_track_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=20, ge=1, le=100)


class RecommendationItem(BaseModel):
    track_id: str
    rank: int
    score: float
    relevance_score: float
    taste_score: float
    context_score: float
    novelty_score: float
    diversity_score: float
    category: Literal["familiar", "discovery", "unexpected"]
    reason_code: str
    reason: str
    freshness_score: float = 0.0
    repeat_affinity_score: float = 0.0
    skip_penalty: float = 0.0
    matched_on: list[str] = Field(default_factory=list)
    seed_similarity_score: float | None = None


class RecommendationResponse(BaseModel):
    recommendation_id: str
    context_id: str | None = None
    strategy: str
    model_version: str = "ranker-v2"
    context_summary: str = ""
    tracks: list[RecommendationItem] = Field(default_factory=list)
    cache_hit: bool = False
    used_metadata_fallback: bool = False
    embedding_coverage: float | None = None
    mode: str = "standard"


class FeedbackRequest(BaseModel):
    user_id: str
    recommendation_id: str | None = None
    track_id: str | None = None
    context_id: str | None = None
    feedback_type: Literal[
        "liked",
        "disliked",
        "not_my_mood",
        "too_repetitive",
        "too_slow",
        "too_fast",
        "too_sad",
        "too_aggressive",
        "want_more_like_this",
        "want_something_different",
    ]
    feedback_value: dict[str, Any] = Field(default_factory=dict)


class FeedbackResponse(BaseModel):
    accepted: bool = True
    feedback_id: str
    context_updated: bool = False
    taste_updated: bool = False


class TrackAnalyzeRequest(BaseModel):
    audio_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    track_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    result: dict[str, Any] | None = None
    error: str | None = None


class GamificationMissionSuggestion(BaseModel):
    title: str
    description: str
    challenge_type: Literal["streams", "likes", "shares", "login", "explore"]
    target_count: int = Field(ge=1, le=50)
    xp_reward: int = Field(ge=10, le=300)
    action_route: str = "/explore"
    reason: str = ""


class GamificationSuggestionRequest(BaseModel):
    user_id: str
    level: int = Field(default=1, ge=1, le=20)
    streak_days: int = Field(default=0, ge=0)
    completed_today: int = Field(default=0, ge=0)
    favorite_genres: list[str] = Field(default_factory=list)


class GamificationSuggestionResponse(BaseModel):
    tip: str
    source: Literal["llm", "heuristic_fallback"] = "heuristic_fallback"
    missions: list[GamificationMissionSuggestion] = Field(default_factory=list)


class LyricsSyncRequest(BaseModel):
    title: str
    artist: str = ""
    plain_text: str = ""
    duration_seconds: int = Field(default=0, ge=0, le=3600)
    language: str = "fa"
    audio_url: str = ""


class LyricsSyncResponse(BaseModel):
    content: str
    source: Literal[
        "lrclib",
        "asr_forced_align",
        "audio_envelope_sync",
        "estimated_sync",
        "none",
    ]
    language: str = "fa"
    line_count: int = 0
    message: str = ""
    confidence: float = 0.0
    anchored_ratio: float = 0.0
    audio_analyzed: bool = False
    asr_provider: str = ""
    alignment_quality: Literal[
        "exact_lrclib",
        "audio_word_aligned",
        "audio_envelope_estimated",
        "text_estimated",
        "none",
    ] = "none"
    asr_configured: bool = False
