from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta

import httpx
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.internal_v1.auth import require_internal_token
from app.config import settings
from app.domain.intelligence.schemas import (
    ContextParseRequest,
    ContextPatchRequest,
    ContextSession,
    EnergyRange,
    FeedbackRequest,
    FeedbackResponse,
    GamificationMissionSuggestion,
    GamificationSuggestionRequest,
    GamificationSuggestionResponse,
    JobStatusResponse,
    LyricsSyncRequest,
    LyricsSyncResponse,
    ListeningEvent,
    MusicIntent,
    RecommendationRefreshRequest,
    RecommendationRequest,
    RecommendationResponse,
    TasteProfile,
    TrackAnalyzeRequest,
)
from app.engines.recommendation.engine import RecommendationEngine
from app.engines.taste.profiler import build_taste_profile
from app.infrastructure.cache import cache
from app.infrastructure.store import store
from app.providers.llm.router import build_default_llm_router

router = APIRouter()
llm_router = build_default_llm_router()
rec_engine = RecommendationEngine()


@router.get("/health", tags=["internal-health"])
async def internal_health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "schema": settings.db_schema,
        "llm_configured": bool(settings.llm_enabled and settings.llm_model),
        "llm_model": settings.llm_model or "heuristic_fallback",
    }


@router.post(
    "/context/parse",
    response_model=ContextSession,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-context"],
)
async def parse_context(req: ContextParseRequest) -> ContextSession:
    intent = await llm_router.parse_intent(req.message, language=req.language)
    ctx_id = str(uuid.uuid4())
    session = ContextSession(
        context_id=ctx_id,
        user_id=req.user_id,
        session_id=req.session_id,
        message=req.message,
        intent=intent.intent,
        activity=intent.activity,
        mood=intent.mood,
        target_energy=intent.target_energy,
        target_valence=intent.target_valence,
        discovery_level=intent.discovery_level,
        familiarity=intent.familiarity,
        avoid=intent.avoid,
        desired_genres=intent.desired_genres,
        confidence=intent.confidence,
        source=intent.source,
        model_used=intent.model_used,
        summary=intent.summary,
        expires_at=datetime.now(UTC) + timedelta(seconds=settings.context_session_ttl_seconds),
    )
    await store.save_context(session)
    return session


@router.patch(
    "/context/{context_id}",
    response_model=ContextSession,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-context"],
)
async def patch_context(context_id: str, req: ContextPatchRequest) -> ContextSession:
    session = await store.get_context(context_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"code": "CONTEXT_NOT_FOUND", "message": "Context session expired or not found"}},
        )

    if req.activity is not None:
        session.activity = req.activity
    if req.mood is not None:
        session.mood = req.mood
    if req.target_energy is not None:
        session.target_energy = req.target_energy
    if req.target_valence is not None:
        session.target_valence = req.target_valence
    if req.discovery_level is not None:
        session.discovery_level = req.discovery_level
        session.familiarity = round(1.0 - req.discovery_level, 2)
    if req.familiarity is not None:
        session.familiarity = req.familiarity
    if req.desired_genres is not None:
        session.desired_genres = req.desired_genres

    avoid_set = list(dict.fromkeys(session.avoid))
    for item in req.add_avoid:
        if item not in avoid_set:
            avoid_set.append(item)
    if req.remove_avoid:
        remove_set = set(req.remove_avoid)
        avoid_set = [a for a in avoid_set if a not in remove_set]
    session.avoid = avoid_set
    session.source = "manual"

    await store.save_context(session)
    return session


@router.post(
    "/recommendations",
    response_model=RecommendationResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-recommendations"],
)
async def create_recommendations(req: RecommendationRequest) -> RecommendationResponse:
    context_session: ContextSession | None = None
    if req.context_id:
        context_session = await store.get_context(req.context_id)

    if req.context is not None:
        intent = req.context
    elif context_session is not None:
        intent = MusicIntent(
            intent=context_session.intent,
            activity=context_session.activity,
            mood=context_session.mood,
            target_energy=context_session.target_energy,
            target_valence=context_session.target_valence,
            discovery_level=context_session.discovery_level,
            familiarity=context_session.familiarity,
            avoid=context_session.avoid,
            desired_genres=context_session.desired_genres,
            confidence=context_session.confidence,
            source="manual" if context_session.source == "manual" else "llm" if context_session.source == "llm" else "heuristic_fallback",
            model_used=context_session.model_used,
            summary=context_session.summary,
        )
    elif req.message:
        intent = await llm_router.parse_intent(req.message)
    else:
        intent = MusicIntent()

    profile = req.taste_profile or await store.get_profile(req.user_id)

    # Cache lookup keyed by user + strategy + intent + candidate IDs
    cache_key_payload = {
        "u": req.user_id,
        "s": req.strategy,
        "l": req.limit,
        "ctx": intent.model_dump(mode="json"),
        "ex": sorted(req.exclude_track_ids),
        "c": [c.track_id for c in req.candidates],
    }
    cache_hash = hashlib.sha256(json.dumps(cache_key_payload, sort_keys=True).encode()).hexdigest()[:24]
    cache_key = f"muse:ai:rec:{cache_hash}"
    cached = await cache.get(cache_key)
    if cached:
        resp = RecommendationResponse.model_validate_json(cached)
        resp.cache_hit = True
        return resp

    resp = rec_engine.recommend(
        candidates=req.candidates,
        intent=intent,
        profile=profile,
        strategy=req.strategy,
        limit=req.limit,
        exclude_track_ids=req.exclude_track_ids,
        max_per_artist=req.max_per_artist,
        max_per_album=req.max_per_album,
        mmr_lambda=req.mmr_lambda,
        context_id=req.context_id or (context_session.context_id if context_session else None),
    )

    await cache.set(
        cache_key,
        resp.model_dump_json(),
        ttl_seconds=settings.recommendation_cache_ttl_seconds,
    )
    return resp


@router.post(
    "/recommendations/refresh",
    response_model=RecommendationResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-recommendations"],
)
async def refresh_recommendations(req: RecommendationRefreshRequest) -> RecommendationResponse:
    context_session = await store.get_context(req.context_id) if req.context_id else None
    intent = (
        MusicIntent(
            intent=context_session.intent,
            activity=context_session.activity,
            mood=context_session.mood,
            target_energy=context_session.target_energy,
            target_valence=context_session.target_valence,
            discovery_level=context_session.discovery_level,
            familiarity=context_session.familiarity,
            avoid=list(context_session.avoid),
            desired_genres=context_session.desired_genres,
            summary=context_session.summary,
        )
        if context_session
        else MusicIntent()
    )

    if req.adjustments.novelty is not None:
        intent.discovery_level = req.adjustments.novelty
        intent.familiarity = round(1.0 - req.adjustments.novelty, 2)
    if req.adjustments.energy_direction == "higher":
        intent.target_energy = EnergyRange(
            min=min(0.85, intent.target_energy.min + 0.2),
            max=min(1.0, intent.target_energy.max + 0.2),
        )
    elif req.adjustments.energy_direction == "lower":
        intent.target_energy = EnergyRange(
            min=max(0.0, intent.target_energy.min - 0.2),
            max=max(0.2, intent.target_energy.max - 0.2),
        )
    if req.adjustments.avoid_recently_recommended and "recently_played" not in intent.avoid:
        intent.avoid.append("recently_played")
    for item in req.adjustments.add_avoid:
        if item not in intent.avoid:
            intent.avoid.append(item)

    if context_session is not None:
        context_session.discovery_level = intent.discovery_level
        context_session.familiarity = intent.familiarity
        context_session.target_energy = intent.target_energy
        context_session.avoid = intent.avoid
        await store.save_context(context_session)

    profile = await store.get_profile(req.user_id)
    return rec_engine.recommend(
        candidates=req.candidates,
        intent=intent,
        profile=profile,
        strategy="mood_discovery" if intent.discovery_level >= 0.6 else "context_aware",
        limit=req.limit,
        exclude_track_ids=req.exclude_track_ids,
        context_id=req.context_id,
    )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-feedback"],
)
async def submit_feedback(req: FeedbackRequest) -> FeedbackResponse:
    feedback_id = str(uuid.uuid4())
    await store.record_feedback(feedback_id, req)

    context_updated = False
    taste_updated = False

    # Short-term feedback updates ONLY the active session context
    if req.context_id and req.feedback_type in (
        "not_my_mood",
        "too_repetitive",
        "too_slow",
        "too_fast",
        "too_sad",
        "too_aggressive",
        "want_something_different",
    ):
        session = await store.get_context(req.context_id)
        if session is not None:
            if req.feedback_type == "too_sad" and "very_sad" not in session.avoid:
                session.avoid.append("very_sad")
            elif req.feedback_type == "too_aggressive" and "aggressive" not in session.avoid:
                session.avoid.append("aggressive")
            elif req.feedback_type == "too_slow":
                session.target_energy = EnergyRange(
                    min=min(0.85, session.target_energy.min + 0.15),
                    max=min(1.0, session.target_energy.max + 0.15),
                )
            elif req.feedback_type == "too_fast":
                session.target_energy = EnergyRange(
                    min=max(0.0, session.target_energy.min - 0.15),
                    max=max(0.25, session.target_energy.max - 0.15),
                )
            elif req.feedback_type in ("too_repetitive", "want_something_different"):
                session.discovery_level = min(1.0, session.discovery_level + 0.25)
                session.familiarity = round(1.0 - session.discovery_level, 2)
                if "recently_played" not in session.avoid:
                    session.avoid.append("recently_played")
            await store.save_context(session)
            context_updated = True

    if req.feedback_type in ("liked", "disliked"):
        taste_updated = True

    return FeedbackResponse(
        accepted=True,
        feedback_id=feedback_id,
        context_updated=context_updated,
        taste_updated=taste_updated,
    )


@router.get(
    "/profiles/{user_id}",
    response_model=TasteProfile,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-profiles"],
)
async def get_profile(user_id: str) -> TasteProfile:
    existing = await store.get_profile(user_id)
    if existing is not None:
        return existing
    return TasteProfile(user_id=user_id, updated_at=datetime.now(UTC))


@router.post(
    "/profiles/{user_id}/rebuild",
    response_model=TasteProfile,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-profiles"],
)
async def rebuild_profile(user_id: str, events: list[ListeningEvent]) -> TasteProfile:
    existing = await store.get_profile(user_id)
    updated = build_taste_profile(user_id=user_id, events=events, existing=existing)
    await store.save_profile(updated)
    return updated


@router.post(
    "/tracks/{track_id}/analyze",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-tracks"],
)
async def enqueue_track_analysis(track_id: str, req: TrackAnalyzeRequest) -> JobStatusResponse:
    job_id = req.idempotency_key or str(uuid.uuid4())
    existing = store.get_job(job_id)
    if existing is not None:
        return existing
    job = JobStatusResponse(job_id=job_id, track_id=track_id, status="queued")
    store.save_job(job)
    return job


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-tracks"],
)
async def get_job_status(job_id: str) -> JobStatusResponse:
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"code": "JOB_NOT_FOUND", "message": "Analysis job not found"}},
        )
    return job


@router.post(
    "/gamification/missions",
    response_model=GamificationSuggestionResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-gamification"],
)
async def suggest_gamification_missions(
    req: GamificationSuggestionRequest,
) -> GamificationSuggestionResponse:
    genre_hint = req.favorite_genres[0] if req.favorite_genres else "جدید"
    if req.streak_days == 0:
        tip = "با ثبت حضور امروز اولین استمرار خودت را شروع کن و پاداش اضافه بگیر."
    elif req.streak_days < 7:
        remaining = 7 - req.streak_days
        tip = f"فقط {remaining} روز تا نشان «استمرار ۷ روزه» فاصله داری — ادامه بده!"
    else:
        tip = f"عالیه! {req.streak_days} روز متوالی همراه MUSE هستی. امروز یک سبک تازه کشف کن."

    missions = [
        GamificationMissionSuggestion(
            title="کشف سریع امروز",
            description=f"۲ آهنگ از حال‌وهوای {genre_hint} گوش بده",
            challenge_type="streams",
            target_count=2,
            xp_reward=30,
            action_route="/explore",
            reason="مناسب برای شروع سریع و حفظ استمرار",
        ),
        GamificationMissionSuggestion(
            title="حمایت از موزیک محبوب",
            description="۱ آهنگ که حالت را خوب می‌کند لایک کن",
            challenge_type="likes",
            target_count=1,
            xp_reward=25,
            action_route="/ai/mood-explorer",
            reason="پیشنهاد هوشمند بر اساس سلیقه لحظه‌ای",
        ),
        GamificationMissionSuggestion(
            title="معرفی به دوستان",
            description="۱ آهنگ یا کارت لیرک را با دوستانت به اشتراک بگذار",
            challenge_type="shares",
            target_count=1,
            xp_reward=35,
            action_route="/library",
            reason="امتیاز سریع بدون نیاز به پخش طولانی",
        ),
    ]

    if req.level >= 5:
        missions[0] = GamificationMissionSuggestion(
            title="سفر خارج از سلیقه",
            description="۳ آهنگ تازه از کشف تصادفی امروز پخش کن",
            challenge_type="explore",
            target_count=3,
            xp_reward=55,
            action_route="/ai/mood-explorer",
            reason="برای کاربران سطح بالا جهت کشف صداهای جدید",
        )

    return GamificationSuggestionResponse(
        tip=tip,
        source="heuristic_fallback",
        missions=missions,
    )


import difflib
import re


def _format_lrc_time(seconds: float) -> str:
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    secs = clamped - mins * 60
    return f"[{mins:02d}:{secs:05.2f}]"


def _norm_text(s: str) -> str:
    if not s:
        return ""
    s = s.lower().replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[\u064b-\u065f\u0670]", "", s)  # strip Arabic diacritics
    s = re.sub(r"[^\w\s\u0600-\u06ff]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _text_sim(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _lyrics_overlap(plain_a: str, plain_b: str) -> float:
    if not plain_a or not plain_b:
        return 0.0
    tokens_a = {w for w in _norm_text(plain_a).split() if len(w) > 2}
    tokens_b = {w for w in _norm_text(plain_b).split() if len(w) > 2}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / float(max(1, min(len(tokens_a), len(tokens_b))))


def _build_weighted_lrc(plain_text: str, duration_seconds: int) -> tuple[str, int]:
    """Generate stanza-aware weighted LRC timestamps from plain lyrics."""
    raw_lines = [ln.strip() for ln in plain_text.splitlines()]
    entries: list[tuple[str, float]] = []
    pending_break = False
    for ln in raw_lines:
        if not ln:
            pending_break = bool(entries)
            continue
        # Weight by words + characters; short lines take less time than long lines
        words = len(ln.split())
        weight = max(4.0, len(ln) * 0.65 + words * 2.2)
        if pending_break:
            # Add extra pause gap before a new stanza/chorus
            weight += 6.0
            pending_break = False
        entries.append((ln, weight))

    if not entries:
        return "", 0

    total_dur = float(duration_seconds) if duration_seconds > 20 else float(len(entries) * 4 + 16)
    intro = min(10.0, max(3.0, total_dur * 0.07))
    outro = min(8.0, max(3.0, total_dur * 0.06))
    usable = max(float(len(entries) * 1.8), total_dur - intro - outro)

    weight_sum = sum(w for _, w in entries)
    cursor = intro
    out_lines: list[str] = []
    for ln, w in entries:
        out_lines.append(f"{_format_lrc_time(cursor)} {ln}")
        cursor += usable * (w / weight_sum)
    return "\n".join(out_lines), len(out_lines)


def _score_lrclib_candidate(
    item: dict[str, object],
    title: str,
    artist: str,
    duration_seconds: int,
    plain_text: str,
) -> float:
    cand_title = str(item.get("trackName") or "")
    cand_artist = str(item.get("artistName") or "")
    cand_dur = float(item.get("duration") or 0.0)
    cand_plain = str(item.get("plainLyrics") or item.get("syncedLyrics") or "")

    t_sim = _text_sim(title, cand_title)
    score = t_sim * 45.0

    if artist:
        a_sim = _text_sim(artist, cand_artist)
        if a_sim < 0.45:
            score -= 30.0  # strongly reject wrong artist
        else:
            score += a_sim * 35.0
    else:
        score += 10.0

    if duration_seconds > 0 and cand_dur > 0:
        diff = abs(cand_dur - float(duration_seconds))
        if diff <= 2.0:
            score += 20.0
        elif diff <= 5.0:
            score += 12.0
        elif diff <= 10.0:
            score += 5.0
        elif diff > 15.0:
            score -= 25.0

    if plain_text and cand_plain:
        overlap = _lyrics_overlap(plain_text, cand_plain)
        score += overlap * 25.0
        if overlap < 0.2:
            score -= 20.0

    return score


async def _fetch_lrclib(
    title: str,
    artist: str,
    duration_seconds: int,
    plain_text: str = "",
) -> tuple[str, str]:
    headers = {"User-Agent": "MUSE-AI-Service/1.0 (https://music-three-coral.vercel.app)"}
    params: dict[str, str | int] = {"track_name": title}
    if artist:
        params["artist_name"] = artist
    if duration_seconds > 0:
        params["duration"] = duration_seconds

    async with httpx.AsyncClient(timeout=8.0, headers=headers) as client:
        # 1. Exact lookup (must still pass duration/artist sanity check)
        try:
            res = await client.get("https://lrclib.net/api/get", params=params)
            if res.status_code == 200:
                data = res.json()
                if isinstance(data, dict):
                    s = _score_lrclib_candidate(data, title, artist, duration_seconds, plain_text)
                    synced = str(data.get("syncedLyrics") or "").strip()
                    plain = str(data.get("plainLyrics") or "").strip()
                    if s >= 55.0 and (synced or plain):
                        return synced, plain
        except Exception:
            pass

        # 2. Scored fuzzy search (never blindly pick the first item)
        try:
            query = f"{artist} {title}".strip() if artist else title
            res = await client.get("https://lrclib.net/api/search", params={"q": query})
            if res.status_code == 200:
                items = res.json()
                if isinstance(items, list):
                    best_synced = ("", "", 0.0)
                    best_plain = ("", 0.0)
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        sc = _score_lrclib_candidate(item, title, artist, duration_seconds, plain_text)
                        synced = str(item.get("syncedLyrics") or "").strip()
                        plain = str(item.get("plainLyrics") or "").strip()
                        if synced and sc > best_synced[2]:
                            best_synced = (synced, plain, sc)
                        if plain and sc > best_plain[1]:
                            best_plain = (plain, sc)
                    if best_synced[0] and best_synced[2] >= 65.0:
                        return best_synced[0], best_synced[1]
                    if best_plain[0] and best_plain[1] >= 65.0:
                        return "", best_plain[0]
        except Exception:
            pass

    return "", ""


@router.post(
    "/lyrics/sync",
    response_model=LyricsSyncResponse,
    dependencies=[Depends(require_internal_token)],
    tags=["intelligence-lyrics"],
)
async def sync_lyrics_with_internet(req: LyricsSyncRequest) -> LyricsSyncResponse:
    title = req.title.strip()
    artist = req.artist.strip()
    plain_text = req.plain_text.strip()

    synced_from_web = ""
    plain_from_web = ""
    if title:
        synced_from_web, plain_from_web = await _fetch_lrclib(
            title,
            artist,
            req.duration_seconds,
            plain_text,
        )

    if synced_from_web:
        line_count = sum(1 for ln in synced_from_web.splitlines() if ln.strip())
        return LyricsSyncResponse(
            content=synced_from_web,
            source="lrclib",
            language=req.language or "fa",
            line_count=line_count,
            message="Verified synced LRC matched from LRCLIB",
        )

    source_text = plain_text or plain_from_web
    if source_text:
        lrc, count = _build_weighted_lrc(source_text, req.duration_seconds)
        if lrc:
            return LyricsSyncResponse(
                content=lrc,
                source="estimated_sync",
                language=req.language or "fa",
                line_count=count,
                message="Stanza-aware weighted LRC generated (audio forced alignment requires worker)",
            )

    return LyricsSyncResponse(
        content="",
        source="none",
        language=req.language or "fa",
        line_count=0,
        message="No verified synced lyrics found and no plain text provided",
    )
