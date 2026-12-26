"""Cross-worker hot-cache invalidation via optional Redis pub/sub."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)
INVALIDATION_CHANNEL = "sentinel:cache:invalidate"


class CacheInvalidator:
    """Broadcast and receive cache invalidation events across multiple Uvicorn workers."""

    def __init__(self, redis_url: str) -> None:
        try:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "redis package is required for cross-worker cache invalidation "
                '(install with: pip install "sentinel-llm-gateway[enterprise]").'
            ) from exc

        self._redis = aioredis.from_url(redis_url, decode_responses=True)
        self._task: asyncio.Task[None] | None = None

    async def publish(self, scope_key: str | None = None) -> None:
        await self._redis.publish(
            INVALIDATION_CHANNEL, json.dumps({"scope": scope_key or "*"})
        )

    async def _listen(self, on_invalidate: Callable[[str | None], None]) -> None:
        pubsub = self._redis.pubsub()
        await pubsub.subscribe(INVALIDATION_CHANNEL)
        try:
            async for msg in pubsub.listen():
                if msg.get("type") != "message":
                    continue
                try:
                    payload = json.loads(msg["data"])
                    scope = payload.get("scope")
                    on_invalidate(None if scope == "*" else str(scope))
                except Exception:  # noqa: BLE001
                    logger.exception("Failed processing cache invalidation message")
        finally:
            await pubsub.unsubscribe(INVALIDATION_CHANNEL)
            await pubsub.aclose()

    def start(self, on_invalidate: Callable[[str | None], None]) -> None:
        self._task = asyncio.create_task(self._listen(on_invalidate))

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self._redis.aclose()
