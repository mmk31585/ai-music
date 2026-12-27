from __future__ import annotations

import logging
import time
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


class CacheBackend:
    """Redis-backed TTL cache with automatic in-memory fallback."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url if redis_url is not None else settings.redis_url
        self._redis: Any | None = None
        self._redis_init_attempted = False
        self._memory: dict[str, tuple[float, str]] = {}

    async def _get_redis(self) -> Any | None:
        if self._redis_init_attempted:
            return self._redis
        self._redis_init_attempted = True
        if not self._redis_url or self._redis_url == "redis://localhost:6379/0":
            # Avoid blocking connections in dev/test when Redis isn't explicitly configured
            if settings.environment == "test":
                return None
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            await client.ping()
            self._redis = client
        except Exception as exc:
            logger.debug("Redis unavailable, using in-memory cache fallback: %s", exc)
            self._redis = None
        return self._redis

    async def get(self, key: str) -> str | None:
        client = await self._get_redis()
        if client is not None:
            try:
                return await client.get(key)
            except Exception as exc:
                logger.debug("Redis GET failed for %s: %s", key, exc)

        entry = self._memory.get(key)
        if entry is None:
            return None
        expires_at, val = entry
        if time.monotonic() > expires_at:
            self._memory.pop(key, None)
            return None
        return val

    async def set(self, key: str, value: str, ttl_seconds: int = 300) -> None:
        client = await self._get_redis()
        if client is not None:
            try:
                await client.set(key, value, ex=max(1, ttl_seconds))
                return
            except Exception as exc:
                logger.debug("Redis SET failed for %s: %s", key, exc)

        self._memory[key] = (time.monotonic() + max(1, ttl_seconds), value)

    async def delete(self, key: str) -> None:
        client = await self._get_redis()
        if client is not None:
            try:
                await client.delete(key)
            except Exception:
                pass
        self._memory.pop(key, None)


cache = CacheBackend()
