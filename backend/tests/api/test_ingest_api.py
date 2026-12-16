from datetime import UTC, datetime, timedelta
from typing import Any

from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import PredictionLog
from app.schemas import MAX_INGEST_BATCH
from tests.conftest import CreateModel, key


def rec(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"features": {"age": 33.5, "plan": "pro"}, "prediction": 0.82}
    base.update(over)
    return base


async def count_logs(sm: async_sessionmaker[AsyncSession]) -> int:
    async with sm() as s:
        return int(await s.scalar(select(func.count()).select_from(PredictionLog)) or 0)


async def test_requires_valid_api_key(client: AsyncClient, create_model: CreateModel) -> None:
    await create_model(with_reference=False)
    body = {"predictions": [rec()]}
    assert (await client.post("/v1/ingest", json=body)).status_code == 401
    assert (
        await client.post("/v1/ingest", json=body, headers={"X-API-Key": "dg_bogus"})
    ).status_code == 401
    assert (
        await client.post("/v1/ingest", json=body, headers={"X-API-Key": ""})
    ).status_code == 401


async def test_admin_key_is_not_an_ingest_credential(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/ingest", json={"predictions": [rec()]}, headers={"X-Admin-Key": "test-admin-key"}
    )
    assert resp.status_code == 401


async def test_ingest_persists_all_fields(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    model = await create_model(with_reference=False)
    ts = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    body = {
        "predictions": [
            rec(actual_label=1, latency_ms=12.5, timestamp=ts.isoformat()),
            rec(features={"age": None}, prediction="churn"),
        ]
    }
    resp = await client.post("/v1/ingest", json=body, headers=key(model))
    assert resp.status_code == 201
    assert resp.json() == {"model_id": model["id"], "accepted": 2}

    async with sessionmaker() as s:
        rows = (await s.scalars(select(PredictionLog).order_by(PredictionLog.id))).all()
    first, second = rows
    assert str(first.model_id) == model["id"]
    assert first.features_json == {"age": 33.5, "plan": "pro"}
    assert first.prediction == 0.82
    assert first.actual_label == 1
    assert first.latency_ms == 12.5
    assert first.timestamp == ts
    assert first.timestamp.tzinfo is not None

    assert second.features_json == {"age": None}  # missing feature / explicit null allowed
    assert second.prediction == "churn"
    assert second.actual_label is None and second.latency_ms is None
    assert abs(datetime.now(UTC) - second.timestamp) < timedelta(minutes=1)  # server default


async def test_unknown_feature_rejects_whole_batch(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    model = await create_model(with_reference=False)
    body = {"predictions": [rec(), rec(features={"age": 1.0, "ghost": 3})]}
    resp = await client.post("/v1/ingest", json=body, headers=key(model))
    assert resp.status_code == 422
    assert resp.json()["detail"] == [{"index": 1, "feature": "ghost", "error": "unknown feature"}]
    assert await count_logs(sessionmaker) == 0  # atomic


async def test_wrong_feature_types_rejected(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    model = await create_model(with_reference=False)
    for bad in ({"age": "forty"}, {"age": True}):
        resp = await client.post(
            "/v1/ingest", json={"predictions": [rec(features=bad)]}, headers=key(model)
        )
        assert resp.status_code == 422, bad
        assert "expected numeric" in resp.json()["detail"][0]["error"]
    assert await count_logs(sessionmaker) == 0


async def test_categorical_accepts_scalars(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    for v in ("x", 3, True, 1.5, None):
        resp = await client.post(
            "/v1/ingest", json={"predictions": [rec(features={"plan": v})]}, headers=key(model)
        )
        assert resp.status_code == 201, v


async def test_error_report_is_capped(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    body = {"predictions": [rec(features={"ghost": 1}) for _ in range(100)]}
    resp = await client.post("/v1/ingest", json=body, headers=key(model))
    assert resp.status_code == 422
    assert len(resp.json()["detail"]) == 20


async def test_payload_validation(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)

    async def post(predictions: Any) -> int:
        resp = await client.post(
            "/v1/ingest", json={"predictions": predictions}, headers=key(model)
        )
        return resp.status_code

    assert await post([]) == 422
    assert await post([rec()] * (MAX_INGEST_BATCH + 1)) == 422
    assert await post([rec()] * MAX_INGEST_BATCH) == 201
    assert await post([rec(latency_ms=-1)]) == 422
    assert await post([rec(timestamp="2026-01-01T00:00:00")]) == 422  # naive datetime
    assert await post([{"features": {"age": 1.0}}]) == 422  # prediction missing
    assert await post([rec(prediction=None)]) == 422
    assert await post([rec(extra=1)]) == 422
    assert await post("nope") == 422


async def test_non_finite_numbers_rejected(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    # httpx refuses to serialise NaN, so send the raw JSON token Python's parser accepts.
    raw = '{"predictions":[{"features":{"age":NaN},"prediction":1}]}'
    resp = await client.post(
        "/v1/ingest", content=raw, headers={**key(model), "Content-Type": "application/json"}
    )
    assert resp.status_code == 422


async def test_keys_are_scoped_to_their_model(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    a = await create_model(with_reference=False)
    b = await create_model(with_reference=False)
    await client.post("/v1/ingest", json={"predictions": [rec()]}, headers=key(a))
    async with sessionmaker() as s:
        owners = {str(m) for m in (await s.scalars(select(PredictionLog.model_id))).all()}
    assert owners == {a["id"]}
    assert b["id"] not in owners
