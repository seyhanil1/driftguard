from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.cache import MemoryCache
from app.config import Settings
from tests.conftest import ADMIN, CreateModel, key, make_features, to_columns
from tests.helpers import ingest_rows


async def get(client: AsyncClient, path: str, **params: Any) -> dict[str, Any]:
    resp = await client.get(path, params=params, headers=ADMIN)
    assert resp.status_code == 200, resp.text
    data: dict[str, Any] = resp.json()
    return data


# ---------------------------------------------------------------------------- overview


async def test_overview_empty_model(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model()
    ov = await get(client, f"/v1/models/{model['id']}/overview")
    assert ov["name"] == model["name"] and ov["version"] == "1.0.0"
    assert ov["total_predictions"] == 0 and ov["window_predictions"] == 0
    assert ov["avg_latency_ms"] is None and ov["p95_latency_ms"] is None
    assert ov["first_prediction_at"] is None and ov["last_prediction_at"] is None
    assert ov["latest_drift"] is None and ov["drift_status"] == "insufficient_data"
    assert ov["active_alerts"] == {"total": 0, "warning": 0, "drift": 0}
    assert ov["features_monitored"] == 2


async def test_overview_traffic_latency_drift_and_alerts(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    now = datetime.now(UTC)
    old = make_features(rng, 40)
    new = make_features(rng, 300, age_mean=60)
    lat_new = [float(x) for x in rng.gamma(4.0, 10.0, 300)]
    await ingest_rows(client, model, old, timestamp=now - timedelta(days=3), latencies=[500.0] * 40)
    await ingest_rows(client, model, new, latencies=lat_new)

    base = f"/v1/models/{model['id']}"
    ov = await get(client, f"{base}/overview")
    assert ov["total_predictions"] == 340 and ov["window_predictions"] == 300
    assert ov["avg_latency_ms"] == pytest.approx(np.mean(lat_new))  # old rows excluded
    assert ov["p95_latency_ms"] == pytest.approx(np.percentile(lat_new, 95))
    assert ov["latest_drift"] is None
    assert ov["active_alerts"]["total"] == 0

    await client.get(f"{base}/drift", headers=ADMIN)
    ov = await get(client, f"{base}/overview")
    assert ov["drift_status"] == "drift"
    latest = ov["latest_drift"]
    assert latest["status"] == "drift"
    feats = {f["feature_name"]: f for f in latest["features"]}
    assert set(feats) == {"age", "plan"}
    assert feats["age"]["status"] == "drift" and feats["age"]["psi_score"] > 0.25
    assert feats["age"]["feature_type"] == "numeric"
    assert ov["active_alerts"] == {"total": 1, "warning": 0, "drift": 1}

    # acknowledging removes it from the active count
    [alert] = (await client.get(f"{base}/alerts", headers=ADMIN)).json()
    await client.post(f"/v1/alerts/{alert['id']}/acknowledge", headers=ADMIN)
    assert (await get(client, f"{base}/overview"))["active_alerts"]["total"] == 0

    wide = await get(client, f"{base}/overview", window_hours=24 * 7)
    assert wide["window_predictions"] == 340


async def test_overview_latest_drift_is_newest_window(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    now = datetime.now(UTC)
    await ingest_rows(
        client, model, make_features(rng, 300, age_mean=60), timestamp=now - timedelta(hours=5)
    )
    await ingest_rows(client, model, make_features(rng, 300), timestamp=now - timedelta(minutes=5))
    base = f"/v1/models/{model['id']}"
    # Evaluate the *newer* window first, then backfill an older one: newest window wins.
    await client.get(f"{base}/drift", params={"window_hours": 1}, headers=ADMIN)
    await client.get(
        f"{base}/drift",
        params={"window_hours": 1, "as_of": (now - timedelta(hours=4, minutes=55)).isoformat()},
        headers=ADMIN,
    )
    ov = await get(client, f"{base}/overview")
    assert ov["drift_status"] == "ok"


async def test_overview_cache_serves_traffic_stats_but_not_alerts(
    app: FastAPI, client: AsyncClient, create_model: CreateModel, rng: np.random.Generator,
    settings: Settings,
) -> None:  # fmt: skip
    settings.overview_cache_ttl_seconds = 60
    app.state.cache = MemoryCache()
    model = await create_model()
    await ingest_rows(client, model, make_features(rng, 50))
    url = f"/v1/models/{model['id']}/overview"
    assert (await get(client, url))["total_predictions"] == 50
    await ingest_rows(client, model, make_features(rng, 50))
    assert (await get(client, url))["total_predictions"] == 50  # cached
    settings.overview_cache_ttl_seconds = 0
    assert (await get(client, url))["total_predictions"] == 100  # cache bypassed


async def test_overview_access_control(client: AsyncClient, create_model: CreateModel) -> None:
    a, b = await create_model(), await create_model()
    url = f"/v1/models/{a['id']}/overview"
    assert (await client.get(url)).status_code == 401
    assert (await client.get(url, headers=key(b))).status_code == 401
    assert (await client.get(url, headers=key(a))).status_code == 200
    ghost = "/v1/models/00000000-0000-0000-0000-000000000000/overview"
    assert (await client.get(ghost, headers=ADMIN)).status_code == 404
    assert (await client.get(url + "?window_hours=0", headers=ADMIN)).status_code == 422


# ----------------------------------------------------------------------------- history


async def test_history_series(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    now = datetime.now(UTC)
    base = f"/v1/models/{model['id']}"
    # Four simulated hours: two stable, two drifting; evaluated out of order on purpose.
    ends = [now - timedelta(hours=h) for h in (3, 2, 1, 0)]
    shifts = [40.0, 40.0, 55.0, 62.0]
    for end, mean in zip(ends, shifts, strict=True):
        await ingest_rows(
            client,
            model,
            make_features(rng, 200, age_mean=mean),
            timestamp=end - timedelta(minutes=30),
        )
    for end in (ends[2], ends[0], ends[3], ends[1]):
        r = await client.get(
            f"{base}/drift",
            params={"window_hours": 1, "as_of": end.isoformat()},
            headers=ADMIN,
        )
        assert r.status_code == 200

    hist = await get(client, f"{base}/drift/history")
    assert {s["feature_name"] for s in hist["series"]} == {"age", "plan"}
    age = next(s for s in hist["series"] if s["feature_name"] == "age")
    assert age["feature_type"] == "numeric"
    pts = age["points"]
    assert len(pts) == 4
    ends_seen = [p["window_end"] for p in pts]
    assert ends_seen == sorted(ends_seen)  # chronological regardless of evaluation order
    psi = [p["psi_score"] for p in pts]
    assert psi[0] < 0.25 and psi[1] < 0.25 and psi[2] > 0.25 and psi[3] > psi[2]
    assert [p["status"] for p in pts][-2:] == ["drift", "drift"]
    assert {"ks_pvalue", "wasserstein_dist", "missing_rate", "current_size"} <= set(pts[0])

    only = await get(client, f"{base}/drift/history", feature="plan")
    assert [s["feature_name"] for s in only["series"]] == ["plan"]
    limited = await get(client, f"{base}/drift/history", limit_per_feature=2)
    assert all(len(s["points"]) == 2 for s in limited["series"])
    limited_age = next(s for s in limited["series"] if s["feature_name"] == "age")
    assert [p["window_end"] for p in limited_age["points"]] == ends_seen[-2:]  # newest kept
    recent = await get(client, f"{base}/drift/history", hours=1)
    assert all(len(s["points"]) <= 2 for s in recent["series"])
    assert (await get(client, f"{base}/drift/history", feature="nope"))["series"] == []


async def test_history_empty_and_validation(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model()
    url = f"/v1/models/{model['id']}/drift/history"
    assert (await get(client, url))["series"] == []
    assert (await client.get(url, params={"hours": 0}, headers=ADMIN)).status_code == 422
    assert (
        await client.get(url, params={"limit_per_feature": 0}, headers=ADMIN)
    ).status_code == 422
    assert (await client.get(url)).status_code == 401


# ------------------------------------------------------------------------ distribution


async def test_numeric_distribution(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    rows = make_features(rng, 400, age_mean=55)
    rows[0]["age"] = 10_000.0  # far above the reference range
    rows[1]["age"] = -10_000.0  # far below
    rows[2]["age"] = None
    await ingest_rows(client, model, rows)
    d = await get(client, f"/v1/models/{model['id']}/features/age/distribution")

    assert d["feature_name"] == "age" and d["feature_type"] == "numeric"
    assert d["categories"] is None
    bins = d["bins"]
    assert len(bins) == 10
    assert sum(b["reference_count"] for b in bins) == d["reference_size"] == 1000
    assert sum(b["reference_fraction"] for b in bins) == pytest.approx(1.0)
    assert sum(b["current_count"] for b in bins) == d["current_size"] == 399
    assert sum(b["current_fraction"] for b in bins) == pytest.approx(1.0)
    assert all(b["lower"] < b["upper"] for b in bins)
    assert [b["lower"] for b in bins[1:]] == [b["upper"] for b in bins[:-1]]  # contiguous
    assert d["current_below_reference_range"] == 1
    assert d["current_above_reference_range"] >= 1  # the outlier + the genuinely shifted tail
    assert d["current_missing_rate"] == pytest.approx(1 / 400)
    assert d["reference_missing_rate"] == 0.0
    # Drifted right: reference is flat (equal-frequency), current piles up in the top bins.
    assert bins[-1]["current_fraction"] > 3 * bins[-1]["reference_fraction"]
    assert d["current_summary"]["count"] == 399 and d["current_summary"]["mean"] > 50
    assert d["reference_summary"]["count"] == 1000 and d["reference_summary"]["sample"] is None


async def test_categorical_distribution_with_unseen_category(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    rows = make_features(rng, 200)
    rows += [{"age": 40.0, "plan": "crypto"} for _ in range(100)]
    await ingest_rows(client, model, rows)
    d = await get(client, f"/v1/models/{model['id']}/features/plan/distribution")
    assert d["feature_type"] == "categorical" and d["bins"] is None
    cats = {c["category"]: c for c in d["categories"]}
    assert set(cats) == {"free", "pro", "enterprise", "crypto"}
    assert cats["crypto"]["unseen_in_reference"] is True
    assert cats["crypto"]["reference_count"] == 0 and cats["crypto"]["current_count"] == 100
    assert cats["crypto"]["current_fraction"] == pytest.approx(100 / 300)
    assert cats["free"]["unseen_in_reference"] is False
    assert sum(c["reference_fraction"] for c in cats.values()) == pytest.approx(1.0)
    assert sum(c["current_fraction"] for c in cats.values()) == pytest.approx(1.0)
    assert d["current_size"] == 300


async def test_categorical_distribution_caps_categories(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    rows = [{"age": 1.0, "plan": f"p{i % 12}"} for i in range(240)]
    await ingest_rows(client, model, rows)
    d = await get(client, f"/v1/models/{model['id']}/features/plan/distribution", max_categories=4)
    names = [c["category"] for c in d["categories"]]
    assert len(names) == 5 and names[-1] == "__other__"
    other = d["categories"][-1]
    assert other["unseen_in_reference"] is True and other["current_count"] > 0
    assert sum(c["current_count"] for c in d["categories"]) == 240


async def test_distribution_window_and_as_of(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    now = datetime.now(UTC)
    await ingest_rows(client, model, make_features(rng, 60), timestamp=now - timedelta(hours=10))
    await ingest_rows(client, model, make_features(rng, 90))
    url = f"/v1/models/{model['id']}/features/age/distribution"
    assert (await get(client, url, window_hours=1))["current_size"] == 90
    assert (await get(client, url, window_hours=24))["current_size"] == 150
    past = await get(
        client, url, window_hours=1, as_of=(now - timedelta(hours=9, minutes=30)).isoformat()
    )
    assert past["current_size"] == 60


async def test_distribution_errors(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model()
    ref_only_age = await create_model(reference_data={"age": [float(i) for i in range(100)]})
    assert (
        await client.get(f"/v1/models/{model['id']}/features/ghost/distribution", headers=ADMIN)
    ).status_code == 404
    no_ref = await client.get(
        f"/v1/models/{ref_only_age['id']}/features/plan/distribution", headers=ADMIN
    )
    assert no_ref.status_code == 404 and "no reference" in no_ref.json()["detail"]
    assert (
        await client.get(f"/v1/models/{model['id']}/features/age/distribution")
    ).status_code == 401
    bad = await client.get(
        f"/v1/models/{model['id']}/features/age/distribution?max_categories=0", headers=ADMIN
    )
    assert bad.status_code == 422


# ---------------------------------------------------------------------- as_of semantics


async def test_as_of_validation(client: AsyncClient, create_model: CreateModel) -> None:
    model = await create_model()
    url = f"/v1/models/{model['id']}/drift"
    future = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    resp = await client.get(url, params={"as_of": future}, headers=ADMIN)
    assert resp.status_code == 422 and "future" in resp.json()["detail"]
    assert (await client.get(url, params={"as_of": "yesterday"}, headers=ADMIN)).status_code == 422
    naive = (datetime.now(UTC) - timedelta(hours=1)).replace(tzinfo=None).isoformat()
    ok = await client.get(url, params={"as_of": naive}, headers=ADMIN)  # naive == UTC
    assert ok.status_code == 200
    assert ok.json()["window_end"].startswith(naive[:13])


# ------------------------------------------------------------ prediction drift / quality


async def test_prediction_drift_is_monitored(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    ref_rows = make_features(rng, 1000)
    ref_pred = [float(x) for x in rng.beta(2, 8, 1000)]  # low default probabilities
    model = await create_model(reference_data={**to_columns(ref_rows), "__prediction__": ref_pred})
    assert model["reference_features"] == ["__prediction__", "age", "plan"]

    rows = make_features(rng, 400)  # inputs unchanged...
    preds = [float(x) for x in rng.beta(6, 4, 400)]  # ...but outputs shift to high risk
    await ingest_rows(client, model, rows, predictions=preds)
    data = await get(client, f"/v1/models/{model['id']}/drift")
    by = {r["feature_name"]: r for r in data["reports"]}
    assert by["age"]["status"] == "ok" and by["plan"]["status"] == "ok"
    assert by["__prediction__"]["status"] == "drift"
    assert by["__prediction__"]["feature_type"] == "numeric"
    assert data["features_without_reference"] == []
    [alert] = (await client.get(f"/v1/models/{model['id']}/alerts", headers=ADMIN)).json()
    assert alert["feature_name"] == "__prediction__"

    dist = await get(client, f"/v1/models/{model['id']}/features/__prediction__/distribution")
    assert dist["feature_type"] == "numeric" and dist["current_size"] == 400


async def test_categorical_prediction_reference_is_inferred(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model(with_reference=False)
    resp = await client.post(
        f"/v1/models/{model['id']}/reference",
        json={"data": {"__prediction__": ["approve"] * 80 + ["deny"] * 40}},
        headers=ADMIN,
    )
    assert resp.status_code == 200 and resp.json()["reference_features"] == ["__prediction__"]
    dist = await get(client, f"/v1/models/{model['id']}/features/__prediction__/distribution")
    assert dist["feature_type"] == "categorical"


async def test_prediction_name_is_reserved_in_schema(client: AsyncClient) -> None:
    body = {
        "name": "r",
        "version": "1",
        "feature_schema": [{"name": "__prediction__", "type": "numeric"}],
    }
    resp = await client.post("/v1/models", json=body, headers=ADMIN)
    assert resp.status_code == 422


async def test_missing_value_surge_raises_alert(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    rows = make_features(rng, 300)
    for r in rows[:100]:
        r["age"] = None
    await ingest_rows(client, model, rows)
    data = await get(client, f"/v1/models/{model['id']}/drift")
    age = next(r for r in data["reports"] if r["feature_name"] == "age")
    assert age["missing_rate"] == pytest.approx(1 / 3, abs=0.01)
    assert age["status"] == "drift"
    assert age["current_size"] == 200
    [a] = (await client.get(f"/v1/models/{model['id']}/alerts", headers=ADMIN)).json()
    assert a["feature_name"] == "age" and "missing" in a["message"]


async def test_extreme_value_burst_raises_alert(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    rows = make_features(rng, 300)
    for r in rows[:75]:
        r["age"] = r["age"] * 1000
    await ingest_rows(client, model, rows)
    data = await get(client, f"/v1/models/{model['id']}/drift")
    age = next(r for r in data["reports"] if r["feature_name"] == "age")
    assert age["out_of_range_rate"] == pytest.approx(0.25, abs=0.02)
    assert age["status"] == "drift"
    assert age["wasserstein_dist"] > 1000
