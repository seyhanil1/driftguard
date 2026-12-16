from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import DriftReport
from tests.conftest import ADMIN, SCHEMA, CreateModel, key, make_features


async def ingest(
    client: AsyncClient, model: dict[str, Any], rows: list[dict[str, Any]], **extra: Any
) -> None:
    for i in range(0, len(rows), 500):
        chunk = rows[i : i + 500]
        body = {"predictions": [{"features": r, "prediction": 0.5, **extra} for r in chunk]}
        resp = await client.post("/v1/ingest", json=body, headers=key(model))
        assert resp.status_code == 201, resp.text


def by_feature(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["feature_name"]: r for r in payload["reports"]}


async def count_reports(sm: async_sessionmaker[AsyncSession]) -> int:
    async with sm() as s:
        return int(await s.scalar(select(func.count()).select_from(DriftReport)) or 0)


async def test_no_reference_is_conflict(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    resp = await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)
    assert resp.status_code == 409
    assert "reference" in resp.json()["detail"]


async def test_same_distribution_is_ok(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 600))

    resp = await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)
    assert resp.status_code == 200
    data = resp.json()
    assert data["sample_count"] == 600
    assert data["overall_status"] == "ok"
    assert data["features_without_reference"] == []

    age, plan = by_feature(data)["age"], by_feature(data)["plan"]
    assert age["feature_type"] == "numeric" and plan["feature_type"] == "categorical"
    assert age["status"] == "ok" and plan["status"] == "ok"
    assert age["psi_score"] < 0.1
    assert age["ks_stat"] is not None and age["ks_pvalue"] is not None
    assert age["wasserstein_dist"] is not None and age["wasserstein_dist"] < 2
    assert age["chi2_stat"] is None
    assert plan["psi_score"] < 0.1
    assert plan["chi2_pvalue"] is not None and plan["ks_stat"] is None
    assert age["reference_size"] == 1000 and age["current_size"] == 600


async def test_drifted_traffic_is_detected(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 600, age_mean=58, plan_p=(0.1, 0.3, 0.6)))

    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    assert data["overall_status"] == "drift"
    age, plan = by_feature(data)["age"], by_feature(data)["plan"]
    assert age["status"] == "drift" and age["psi_score"] > 0.25
    assert age["ks_pvalue"] < 1e-6
    assert 15 < age["wasserstein_dist"] < 21  # mean shifted by 18
    assert plan["status"] == "drift" and plan["chi2_pvalue"] < 1e-6


async def test_single_drifting_feature_sets_overall_status(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 600, age_mean=58))  # plan unchanged
    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    feats = by_feature(data)
    assert feats["age"]["status"] == "drift"
    assert feats["plan"]["status"] == "ok"
    assert data["overall_status"] == "drift"


async def test_no_traffic_is_insufficient_data(
    client: AsyncClient, create_model: CreateModel
) -> None:
    model = await create_model()
    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    assert data["sample_count"] == 0
    assert data["overall_status"] == "insufficient_data"
    for r in data["reports"]:
        assert r["status"] == "insufficient_data"
        assert r["psi_score"] is None and r["current_size"] == 0


async def test_few_samples_is_insufficient_data(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 10, age_mean=90))
    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    assert data["overall_status"] == "insufficient_data"


async def test_unseen_category_and_missing_values(
    client: AsyncClient, create_model: CreateModel
) -> None:
    model = await create_model()
    rows = [{"age": 40.0, "plan": "brand-new"} for _ in range(50)] + [
        {"plan": "free"}
        for _ in range(50)  # age missing
    ]
    await ingest(client, model, rows)
    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    feats = by_feature(data)
    assert feats["plan"]["status"] == "drift"
    assert feats["age"]["current_size"] == 50  # nulls are excluded from numeric stats


async def test_window_and_max_samples(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    old = (datetime.now(UTC) - timedelta(hours=48)).isoformat()
    await ingest(
        client, model, make_features(rng, 100, age_mean=90), timestamp=old
    )  # stale + drifted
    await ingest(client, model, make_features(rng, 120))

    url = f"/v1/models/{model['id']}/drift"
    day = (await client.get(url, headers=ADMIN)).json()
    assert day["sample_count"] == 120
    assert day["overall_status"] == "ok"

    wide = (await client.get(f"{url}?window_hours=72", headers=ADMIN)).json()
    assert wide["sample_count"] == 220
    assert wide["overall_status"] == "drift"

    capped = (await client.get(f"{url}?window_hours=72&max_samples=50", headers=ADMIN)).json()
    assert capped["sample_count"] == 50
    assert capped["overall_status"] == "ok"  # newest rows are the un-drifted ones


async def test_persist_flag(
    client: AsyncClient,
    sessionmaker: async_sessionmaker[AsyncSession],
    create_model: CreateModel,
    rng: np.random.Generator,
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 100))
    url = f"/v1/models/{model['id']}/drift"

    dry = (await client.get(f"{url}?persist=false", headers=ADMIN)).json()
    assert await count_reports(sessionmaker) == 0
    assert all(r["id"] is None for r in dry["reports"])

    stored = (await client.get(url, headers=ADMIN)).json()
    assert await count_reports(sessionmaker) == 2
    ids = {r["id"] for r in stored["reports"]}
    assert None not in ids and len(ids) == 2

    async with sessionmaker() as s:
        rows = {r.feature_name: r for r in (await s.scalars(select(DriftReport))).all()}
    age = by_feature(stored)["age"]
    assert rows["age"].psi_score == age["psi_score"]
    assert rows["age"].ks_pvalue == age["ks_pvalue"]
    assert rows["age"].status == age["status"]
    assert rows["age"].feature_type == "numeric"
    assert rows["plan"].chi2_pvalue is not None
    assert rows["age"].window_end > rows["age"].window_start
    assert str(rows["age"].model_id) == model["id"]

    await client.get(url, headers=ADMIN)
    assert await count_reports(sessionmaker) == 4  # one snapshot per call


async def test_features_without_reference_are_listed(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model(reference_data={"age": [float(x) for x in rng.normal(40, 10, 200)]})
    await ingest(client, model, make_features(rng, 100))
    data = (await client.get(f"/v1/models/{model['id']}/drift", headers=ADMIN)).json()
    assert data["features_without_reference"] == ["plan"]
    assert [r["feature_name"] for r in data["reports"]] == ["age"]


async def test_reupload_reference_changes_verdict(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest(client, model, make_features(rng, 300, age_mean=58))
    url = f"/v1/models/{model['id']}/drift"
    assert by_feature((await client.get(url, headers=ADMIN)).json())["age"]["status"] == "drift"

    shifted = [float(x) for x in rng.normal(58, 10, 1000)]
    resp = await client.post(
        f"/v1/models/{model['id']}/reference", json={"data": {"age": shifted}}, headers=ADMIN
    )
    assert resp.status_code == 200
    assert by_feature((await client.get(url, headers=ADMIN)).json())["age"]["status"] == "ok"


async def test_access_control(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    a = await create_model()
    b = await create_model()
    await ingest(client, a, make_features(rng, 60))
    url = f"/v1/models/{a['id']}/drift"

    assert (await client.get(url)).status_code == 401
    assert (await client.get(url, headers={"X-Admin-Key": "wrong"})).status_code == 401
    assert (await client.get(url, headers=key(b))).status_code == 401
    assert (await client.get(url, headers=key(a))).status_code == 200
    missing = "/v1/models/00000000-0000-0000-0000-000000000000/drift"
    assert (await client.get(missing, headers=ADMIN)).status_code == 404


async def test_query_validation(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model()
    url = f"/v1/models/{model['id']}/drift"
    for q in ("window_hours=0", "window_hours=99999", "max_samples=0", "max_samples=1000000"):
        assert (await client.get(f"{url}?{q}", headers=ADMIN)).status_code == 422, q


async def test_schema_is_preserved(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model(with_reference=False)
    assert model["feature_schema"] == SCHEMA
