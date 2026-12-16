import asyncio
import time
from typing import Any

import pytest
from fastapi import FastAPI

from app.cache import MemoryCache, RedisCache, build_cache
from app.services import scheduler


class TestMemoryCache:
    async def test_get_set_and_expiry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])
        c = MemoryCache()
        assert await c.get("k") is None
        await c.set("k", "v", 10)
        assert await c.get("k") == "v"
        now[0] += 10.5
        assert await c.get("k") is None

    async def test_non_positive_ttl_is_not_stored(self) -> None:
        c = MemoryCache()
        await c.set("k", "v", 0)
        assert await c.get("k") is None

    async def test_bounded_size(self) -> None:
        c = MemoryCache(max_entries=10)
        for i in range(100):
            await c.set(f"k{i}", "v", 60)
        assert len(c._data) <= 10
        assert await c.get("k99") == "v"  # newest survives

    async def test_ping_and_close(self) -> None:
        c = MemoryCache()
        assert await c.ping() is True
        await c.set("a", "b", 5)
        await c.aclose()
        assert await c.get("a") is None


class _FakeRedis:
    def __init__(self, fail: bool = False) -> None:
        self.fail, self.data = fail, {}  # type: bool, dict[str, str]

    async def get(self, key: str) -> str | None:
        if self.fail:
            raise ConnectionError
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        if self.fail:
            raise ConnectionError
        self.data[key] = value

    async def ping(self) -> bool:
        if self.fail:
            raise ConnectionError
        return True

    async def aclose(self) -> None:
        return None


class TestRedisCache:
    def _make(self, fake: _FakeRedis) -> RedisCache:
        c = RedisCache("redis://127.0.0.1:1/0")  # lazy: nothing connects
        c._redis = fake  # type: ignore[assignment]
        return c

    async def test_roundtrip(self) -> None:
        c = self._make(_FakeRedis())
        await c.set("k", "v", 5)
        assert await c.get("k") == "v"
        assert await c.ping() is True
        await c.set("skipped", "v", 0)
        assert await c.get("skipped") is None
        await c.aclose()

    async def test_failures_degrade_to_misses_but_ping_raises(self) -> None:
        c = self._make(_FakeRedis(fail=True))
        assert await c.get("k") is None  # swallowed
        await c.set("k", "v", 5)  # swallowed
        with pytest.raises(ConnectionError):
            await c.ping()  # readiness must see the outage


def test_build_cache_selects_backend() -> None:
    assert build_cache(None).backend == "memory"
    assert build_cache("").backend == "memory"
    assert build_cache("redis://localhost:6379/0").backend == "redis"


async def test_evaluation_loop_survives_cycle_errors(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    async def flaky(_: Any) -> int:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return 0

    monkeypatch.setattr(scheduler, "run_evaluation_cycle", flaky)
    task = asyncio.create_task(scheduler.evaluation_loop(app, 0))
    for _ in range(100):
        if len(calls) >= 3:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) >= 3  # kept going after the first cycle raised
