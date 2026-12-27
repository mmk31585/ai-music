from __future__ import annotations

import json
from datetime import UTC, datetime

from app.config import settings
from app.domain.intelligence.schemas import (
    ContextSession,
    FeedbackRequest,
    JobStatusResponse,
    TasteProfile,
)
from app.infrastructure.cache import CacheBackend, cache


class IntelligenceStore:
    """Ephemeral session context, taste profile, feedback & job store.

    Uses shared Redis when available and falls back to bounded in-memory storage.
    Keeping context sessions separate with TTL guarantees temporary moods never
    overwrite a user's long-term taste profile.
    """

    def __init__(self, cache_backend: CacheBackend) -> None:
        self._cache = cache_backend
        self._feedback_log: list[dict[str, object]] = []
        self._jobs: dict[str, JobStatusResponse] = {}

    async def save_context(self, session: ContextSession) -> None:
        ttl = settings.context_session_ttl_seconds
        await self._cache.set(
            f"muse:ai:ctx:{session.context_id}",
            session.model_dump_json(),
            ttl_seconds=ttl,
        )

    async def get_context(self, context_id: str) -> ContextSession | None:
        raw = await self._cache.get(f"muse:ai:ctx:{context_id}")
        if not raw:
            return None
        session = ContextSession.model_validate_json(raw)
        if session.expires_at.tzinfo is None:
            session.expires_at = session.expires_at.replace(tzinfo=UTC)
        if session.expires_at < datetime.now(UTC):
            await self._cache.delete(f"muse:ai:ctx:{context_id}")
            return None
        return session

    async def save_profile(self, profile: TasteProfile) -> None:
        # 7 days cache TTL; durable persistence lives in intelligence.user_taste_profiles
        await self._cache.set(
            f"muse:ai:profile:{profile.user_id}",
            profile.model_dump_json(),
            ttl_seconds=7 * 86400,
        )

    async def get_profile(self, user_id: str) -> TasteProfile | None:
        raw = await self._cache.get(f"muse:ai:profile:{user_id}")
        if not raw:
            return None
        return TasteProfile.model_validate_json(raw)

    async def record_feedback(self, feedback_id: str, req: FeedbackRequest) -> None:
        entry = {
            "feedback_id": feedback_id,
            **req.model_dump(mode="json"),
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._feedback_log.append(entry)
        # Keep bounded in-memory ring (latest 5000 items)
        if len(self._feedback_log) > 5000:
            self._feedback_log = self._feedback_log[-5000:]
        await self._cache.set(
            f"muse:ai:feedback:{feedback_id}",
            json.dumps(entry),
            ttl_seconds=86400,
        )

    def save_job(self, job: JobStatusResponse) -> None:
        self._jobs[job.job_id] = job

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        return self._jobs.get(job_id)


store = IntelligenceStore(cache)
