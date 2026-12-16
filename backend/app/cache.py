"""Tiny best-effort cache: Redis when configured, in-process memory otherwise.

Cache failures never propagate: a broken Redis degrades to cache misses.
"""

import logging
import time
from collections.abc import Awaitable
from typing import Any, Protocol, cast

from redis.asyncio import Redis

log = logging.getLogger(__name__)


class Cache(Protocol):
    backend: str

    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...
    async def ping(self) -> bool: ...
    async def aclose(self) -> None: ...


class MemoryCache:
    """Single-process TTL cache (the Redis-less fallback)."""

    backend = "memory"

    def __init__(self, max_entries: int = 1024) -> None:
        self._data: dict[str, tuple[float, str]] = {}
        self._max = max_entries

    async def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if expires <= time.monotonic():
            self._data.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        if len(self._data) >= self._max:
            now = time.monotonic()
            self._data = {k: v for k, v in self._data.items() if v[0] > now}
            if len(self._data) >= self._max:  # still full: drop the oldest-expiring half
                keep = sorted(self._data.items(), key=lambda kv: kv[1][0])[self._max // 2 :]
                self._data = dict(keep)
        self._data[key] = (time.monotonic() + ttl_seconds, value)

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        self._data.clear()


class RedisCache:
    backend = "redis"

    def __init__(self, url: str) -> None:
        self._redis: Redis = Redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        try:
            value: str | None = await self._redis.get(key)
            return value
        except Exception:
            log.warning("cache get failed; treating as miss", exc_info=True)
            return None

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        try:
            await self._redis.set(key, value, ex=ttl_seconds)
        except Exception:
            log.warning("cache set failed; ignoring", exc_info=True)

    async def ping(self) -> bool:
        # redis-py types ping() as ``Awaitable[bool] | bool`` (sync/async share stubs).
        return bool(await cast(Awaitable[Any], self._redis.ping()))

    async def aclose(self) -> None:
        await self._redis.aclose()


def build_cache(redis_url: str | None) -> Cache:
    return RedisCache(redis_url) if redis_url else MemoryCache()
