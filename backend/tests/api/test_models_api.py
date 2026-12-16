from typing import Any

import numpy as np
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import MLModel, ReferenceDistribution
from app.security import hash_api_key
from tests.conftest import ADMIN, SCHEMA, CreateModel, key, make_features, to_columns


async def test_create_requires_admin_key(client: AsyncClient) -> None:
    body = {"name": "m", "version": "1", "feature_schema": SCHEMA}
    assert (await client.post("/v1/models", json=body)).status_code == 401
    bad = await client.post("/v1/models", json=body, headers={"X-Admin-Key": "nope"})
    assert bad.status_code == 401


async def test_create_returns_key_once_and_stores_only_hash(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    created = await create_model(with_reference=False)
    assert created["api_key"].startswith("dg_")
    assert created["reference_features"] == []
    assert created["feature_schema"] == SCHEMA

    async with sessionmaker() as s:
        stored = await s.scalar(select(MLModel.api_key).where(MLModel.name == created["name"]))
    assert stored == hash_api_key(created["api_key"])
    assert stored != created["api_key"]

    fetched = (await client.get(f"/v1/models/{created['id']}", headers=ADMIN)).json()
    assert "api_key" not in fetched


async def test_create_with_reference_data(
    sessionmaker: async_sessionmaker[AsyncSession], create_model: CreateModel
) -> None:
    created = await create_model()
    assert created["reference_features"] == ["age", "plan"]
    async with sessionmaker() as s:
        rows = (await s.scalars(select(ReferenceDistribution))).all()
    by_name = {r.feature_name: r for r in rows}
    assert by_name["age"].histogram_bins["type"] == "numeric"
    assert by_name["age"].summary_stats["count"] == 1000
    assert by_name["plan"].histogram_bins["categories"] == ["enterprise", "free", "pro"]


async def test_duplicate_name_version_conflicts(
    client: AsyncClient, create_model: CreateModel
) -> None:
    first = await create_model(with_reference=False, name="dup", version="1")
    resp = await client.post(
        "/v1/models",
        json={"name": "dup", "version": "1", "feature_schema": SCHEMA},
        headers=ADMIN,
    )
    assert resp.status_code == 409
    # Same name, new version is fine; the failed create must not poison the session.
    ok = await client.post(
        "/v1/models",
        json={"name": "dup", "version": "2", "feature_schema": SCHEMA},
        headers=ADMIN,
    )
    assert ok.status_code == 201
    assert ok.json()["id"] != first["id"]


async def test_create_validation_errors(client: AsyncClient, rng: np.random.Generator) -> None:
    cols = to_columns(make_features(rng, 100))

    async def post(**over: Any) -> int:
        body = {"name": "m", "version": "1", "feature_schema": SCHEMA, **over}
        return (await client.post("/v1/models", json=body, headers=ADMIN)).status_code

    assert await post(feature_schema=[]) == 422
    assert await post(feature_schema=[*SCHEMA, SCHEMA[0]]) == 422  # duplicate names
    assert await post(feature_schema=[{"name": "x", "type": "vector"}]) == 422
    assert await post(name="") == 422
    assert await post(extra_field=1) == 422
    assert await post(reference_data={"ghost": [1.0] * 50}) == 422  # not in schema
    assert await post(reference_data={"age": cols["age"][:5]}) == 422  # too few values
    assert await post(reference_data={"age": ["a"] * 50}) == 422  # string in numeric
    assert await post(reference_data={"age": [True] * 50}) == 422  # bool is not numeric
    assert await post(reference_data=cols) == 201  # the valid baseline really is accepted


async def test_reference_with_only_nulls_is_rejected(client: AsyncClient) -> None:
    body = {
        "name": "nulls",
        "version": "1",
        "feature_schema": [{"name": "age", "type": "numeric"}],
        "reference_data": {"age": [None] * 100},
    }
    resp = await client.post("/v1/models", json=body, headers=ADMIN)
    assert resp.status_code == 422
    assert "usable reference values" in resp.json()["detail"]


async def test_too_many_categories_rejected(client: AsyncClient) -> None:
    body = {
        "name": "card",
        "version": "1",
        "feature_schema": [{"name": "user_id", "type": "categorical"}],
        "reference_data": {"user_id": [f"u{i}" for i in range(500)]},
    }
    resp = await client.post("/v1/models", json=body, headers=ADMIN)
    assert resp.status_code == 422
    assert "categories" in resp.json()["detail"]


async def test_failed_reference_does_not_create_model(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    body = {
        "name": "atomic",
        "version": "1",
        "feature_schema": SCHEMA,
        "reference_data": {"age": [1.0, 2.0]},
    }
    assert (await client.post("/v1/models", json=body, headers=ADMIN)).status_code == 422
    async with sessionmaker() as s:
        assert await s.scalar(select(func.count()).select_from(MLModel)) == 0


async def test_list_models_pagination_and_auth(
    client: AsyncClient, create_model: CreateModel
) -> None:
    for _ in range(3):
        await create_model(with_reference=False)
    assert (await client.get("/v1/models")).status_code == 401

    everything = (await client.get("/v1/models", headers=ADMIN)).json()
    assert len(everything) == 3
    page1 = (await client.get("/v1/models?limit=2", headers=ADMIN)).json()
    page2 = (await client.get("/v1/models?limit=2&offset=2", headers=ADMIN)).json()
    assert len(page1) == 2 and len(page2) == 1
    assert {m["id"] for m in page1 + page2} == {m["id"] for m in everything}
    assert (await client.get("/v1/models?limit=0", headers=ADMIN)).status_code == 422


async def test_get_model_access_rules(client: AsyncClient, create_model: CreateModel) -> None:
    a = await create_model(with_reference=False)
    b = await create_model(with_reference=False)
    url = f"/v1/models/{a['id']}"

    assert (await client.get(url, headers=ADMIN)).status_code == 200
    assert (await client.get(url, headers=key(a))).status_code == 200
    assert (await client.get(url, headers=key(b))).status_code == 401  # other model's key
    assert (await client.get(url)).status_code == 401

    missing = "/v1/models/00000000-0000-0000-0000-000000000000"
    assert (await client.get(missing, headers=ADMIN)).status_code == 404
    # Unauthenticated callers cannot tell missing from existing.
    assert (await client.get(missing)).status_code == 401
    assert (await client.get("/v1/models/not-a-uuid", headers=ADMIN)).status_code == 422


async def test_upload_reference_replaces_only_given_features(
    client: AsyncClient,
    sessionmaker: async_sessionmaker[AsyncSession],
    create_model: CreateModel,
    rng: np.random.Generator,
) -> None:
    model = await create_model()
    new_ages = [float(x) for x in rng.normal(70, 5, 200)]
    resp = await client.post(
        f"/v1/models/{model['id']}/reference", json={"data": {"age": new_ages}}, headers=key(model)
    )
    assert resp.status_code == 200
    assert resp.json()["reference_features"] == ["age", "plan"]

    async with sessionmaker() as s:
        rows = {r.feature_name: r for r in (await s.scalars(select(ReferenceDistribution))).all()}
    assert len(rows) == 2
    assert rows["age"].summary_stats["count"] == 200
    assert rows["age"].summary_stats["mean"] > 60
    assert rows["plan"].summary_stats["count"] == 1000  # untouched


async def test_upload_reference_errors(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    url = f"/v1/models/{model['id']}/reference"
    assert (await client.post(url, json={"data": {"age": [1.0] * 50}})).status_code == 401
    assert (await client.post(url, json={"data": {}}, headers=ADMIN)).status_code == 422
    ghost = await client.post(url, json={"data": {"ghost": [1.0] * 50}}, headers=ADMIN)
    assert ghost.status_code == 422
    short = await client.post(url, json={"data": {"age": [1.0]}}, headers=ADMIN)
    assert short.status_code == 422
