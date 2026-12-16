import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from pydantic import SecretStr, ValidationError

from app.config import Settings
from tests.conftest import FakeRedisCache


async def test_liveness(client: AsyncClient) -> None:
    for path in ("/health", "/health/live"):
        resp = await client.get(path)
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


async def test_readiness_ok(client: AsyncClient) -> None:
    resp = await client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "checks": {"database": "ok", "redis": "ok"}}


async def test_readiness_degraded_when_redis_down(client: AsyncClient, app: FastAPI) -> None:
    app.state.cache = FakeRedisCache(healthy=False)
    resp = await client.get("/health/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["checks"] == {"database": "ok", "redis": "unavailable"}


async def test_openapi_lists_core_routes(client: AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]
    assert "/v1/ingest" in paths
    assert "/v1/models" in paths
    assert "/v1/models/{model_id}/drift" in paths


PG = "postgresql+asyncpg://u:p@db/x"


def test_production_rejects_default_admin_key() -> None:
    with pytest.raises(ValidationError, match="ADMIN_API_KEY"):
        Settings(_env_file=None, environment="production", database_url=PG)
    with pytest.raises(ValidationError, match="ADMIN_API_KEY"):
        Settings(
            _env_file=None,
            environment="production",
            database_url=PG,
            admin_api_key=SecretStr("short"),
        )
    ok = Settings(
        _env_file=None,
        environment="production",
        database_url=PG,
        admin_api_key=SecretStr("x" * 32),
    )
    assert ok.environment == "production"
    assert ok.allow_private_webhooks is False


def test_production_rejects_sqlite() -> None:
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(_env_file=None, environment="production", admin_api_key=SecretStr("x" * 32))


def test_local_defaults_need_no_docker() -> None:
    s = Settings(_env_file=None)
    assert s.database_url.startswith("sqlite")
    assert s.redis_url is None
    assert s.allow_private_webhooks is True


def test_blank_optional_settings_become_none() -> None:
    s = Settings(_env_file=None, redis_url=" ", alert_webhook_url="", webhook_signing_secret="")
    assert s.redis_url is None and s.alert_webhook_url is None and s.webhook_signing_secret is None


def test_threshold_ordering_is_validated() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, psi_warning_threshold=0.5, psi_drift_threshold=0.2)


def test_settings_map_to_engine_thresholds() -> None:
    s = Settings(
        _env_file=None,
        psi_warning_threshold=0.2,
        psi_drift_threshold=0.4,
        significance_level=0.05,
        min_current_samples=10,
    )
    t = s.thresholds
    assert (t.psi_warning, t.psi_drift, t.alpha, t.min_samples) == (0.2, 0.4, 0.05, 10)


async def test_readiness_without_redis_uses_memory_fallback(
    client: AsyncClient, app: FastAPI
) -> None:
    from app.cache import MemoryCache

    app.state.cache = MemoryCache()
    resp = await client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json()["checks"] == {"database": "ok", "redis": "disabled"}


# ------------------------------------------------------------------------------- CORS


async def test_cors_preflight_allows_dashboard_origin_and_key_headers(client: AsyncClient) -> None:
    resp = await client.options(
        "/v1/models",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-admin-key,content-type",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"
    allowed = resp.headers["access-control-allow-headers"].lower()
    assert "x-admin-key" in allowed and "x-api-key" in allowed
    assert "access-control-allow-credentials" not in resp.headers


async def test_cors_simple_request_gets_header_only_for_allowed_origins(
    client: AsyncClient,
) -> None:
    ok = await client.get("/health/live", headers={"Origin": "http://127.0.0.1:3000"})
    assert ok.headers["access-control-allow-origin"] == "http://127.0.0.1:3000"
    evil = await client.get("/health/live", headers={"Origin": "http://evil.example"})
    assert evil.status_code == 200  # the API itself is unaffected...
    assert "access-control-allow-origin" not in evil.headers  # ...the browser blocks it


async def test_cors_preflight_from_unknown_origin_is_rejected(client: AsyncClient) -> None:
    resp = await client.options(
        "/v1/models",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers


def test_cors_settings_parsing_and_production_guard() -> None:
    s = Settings(_env_file=None, cors_allow_origins=" http://a.test/ , ,http://b.test ")
    assert s.cors_origins == ["http://a.test", "http://b.test"]
    assert Settings(_env_file=None).cors_origins == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    assert Settings(_env_file=None, cors_allow_origins="").cors_origins == []
    with pytest.raises(ValidationError, match="explicit origins"):
        Settings(
            _env_file=None,
            environment="production",
            database_url=PG,
            admin_api_key=SecretStr("x" * 20),
            cors_allow_origins="*",
        )
