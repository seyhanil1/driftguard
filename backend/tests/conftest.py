from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.main import create_app

ADMIN_KEY = "test-admin-key"
ADMIN = {"X-Admin-Key": ADMIN_KEY}

CreateModel = Callable[..., Awaitable[dict[str, Any]]]


class FakeRedisCache:
    """Stands in for ``RedisCache`` (``backend == "redis"``) without a server."""

    backend = "redis"

    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self.store[key] = value

    async def ping(self) -> bool:
        if not self.healthy:
            raise ConnectionError("redis down")
        return True

    async def aclose(self) -> None:
        return None


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        admin_api_key=SecretStr(ADMIN_KEY),
        overview_cache_ttl_seconds=0,
        webhook_max_attempts=2,
        webhook_backoff_seconds=0,
    )


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        application.state.cache = FakeRedisCache()
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture
def sessionmaker(app: FastAPI) -> async_sessionmaker[AsyncSession]:
    sm: async_sessionmaker[AsyncSession] = app.state.sessionmaker
    return sm


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


SCHEMA = [
    {"name": "age", "type": "numeric"},
    {"name": "plan", "type": "categorical"},
]
PLANS = ["free", "pro", "enterprise"]


def make_features(
    rng: np.random.Generator,
    n: int,
    *,
    age_mean: float = 40.0,
    plan_p: tuple[float, float, float] = (0.6, 0.3, 0.1),
) -> list[dict[str, Any]]:
    ages = rng.normal(age_mean, 10.0, n)
    plans = rng.choice(PLANS, size=n, p=plan_p)
    return [{"age": float(a), "plan": str(p)} for a, p in zip(ages, plans, strict=True)]


def to_columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {k: [r[k] for r in rows] for k in rows[0]}


@pytest.fixture
def create_model(client: AsyncClient, rng: np.random.Generator) -> CreateModel:
    counter = {"n": 0}

    async def _create(
        *, with_reference: bool = True, schema: list[dict[str, str]] | None = None, **overrides: Any
    ) -> dict[str, Any]:
        counter["n"] += 1
        body: dict[str, Any] = {
            "name": f"churn-{counter['n']}",
            "version": "1.0.0",
            "feature_schema": schema or SCHEMA,
        }
        if with_reference:
            body["reference_data"] = to_columns(make_features(rng, 1000))
        body.update(overrides)
        resp = await client.post("/v1/models", json=body, headers=ADMIN)
        assert resp.status_code == 201, resp.text
        data: dict[str, Any] = resp.json()
        return data

    return _create


def key(model: dict[str, Any]) -> dict[str, str]:
    return {"X-API-Key": model["api_key"]}
