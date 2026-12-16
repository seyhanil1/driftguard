import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Alert, DriftReport, MLModel
from app.db.types import utcnow
from app.engine.drift import DriftStatus, FeatureDriftResult, FeatureType
from app.schemas import AlertRead
from app.services.alerts import sync_alerts
from app.services.scheduler import run_evaluation_cycle
from app.services.webhooks import BlockedTargetError, check_target, sign
from tests.conftest import ADMIN, CreateModel, key, make_features
from tests.helpers import ingest_rows


async def drift(client: AsyncClient, model: dict[str, Any], **params: Any) -> dict[str, Any]:
    resp = await client.get(f"/v1/models/{model['id']}/drift", params=params, headers=ADMIN)
    assert resp.status_code == 200, resp.text
    data: dict[str, Any] = resp.json()
    return data


async def alerts(client: AsyncClient, model: dict[str, Any], **params: Any) -> list[dict[str, Any]]:
    resp = await client.get(f"/v1/models/{model['id']}/alerts", params=params, headers=ADMIN)
    assert resp.status_code == 200, resp.text
    data: list[dict[str, Any]] = resp.json()
    return data


# ------------------------------------------------------------------ alert lifecycle


async def test_drift_creates_alerts_and_ok_does_not(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    healthy = await create_model()
    await ingest_rows(client, healthy, make_features(rng, 400))
    await drift(client, healthy)
    assert await alerts(client, healthy) == []

    sick = await create_model()
    await ingest_rows(client, sick, make_features(rng, 400, age_mean=60, plan_p=(0.1, 0.2, 0.7)))
    await drift(client, sick)
    got = await alerts(client, sick)
    assert {a["feature_name"] for a in got} == {"age", "plan"}
    for a in got:
        assert a["severity"] == "drift"
        assert a["state"] == "open"
        assert a["occurrences"] == 1
        assert a["webhook_status"] == "disabled"
        assert a["message"].startswith(a["feature_name"] + ": drift")
        assert a["details"]["psi_score"] > 0.25
        assert a["acknowledged_at"] is None and a["resolved_at"] is None


async def test_persist_false_creates_no_alerts(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    await drift(client, model, persist="false")
    assert await alerts(client, model) == []


async def test_repeated_evaluation_dedups(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    for _ in range(3):
        await drift(client, model)
    got = await alerts(client, model)
    assert len(got) == 1 and got[0]["feature_name"] == "age"
    assert got[0]["occurrences"] == 3


async def test_acknowledge_flow(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    await drift(client, model)
    alert = (await alerts(client, model))[0]

    url = f"/v1/alerts/{alert['id']}/acknowledge"
    assert (await client.post(url)).status_code == 401
    first = await client.post(url, headers=key(model))
    assert first.status_code == 200
    assert first.json()["state"] == "acknowledged"
    stamp = first.json()["acknowledged_at"]
    assert stamp is not None
    again = await client.post(url, headers=ADMIN)  # idempotent, keeps the first timestamp
    assert again.status_code == 200 and again.json()["acknowledged_at"] == stamp

    assert [a["id"] for a in await alerts(client, model, state="acknowledged")] == [alert["id"]]
    assert await alerts(client, model, state="open") == []
    # An acknowledged-but-ongoing issue does not re-alert, it keeps counting.
    await drift(client, model)
    after = await alerts(client, model)
    assert len(after) == 1 and after[0]["occurrences"] == 2 and after[0]["state"] == "acknowledged"


async def test_acknowledge_access_control(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    a = await create_model()
    b = await create_model()
    await ingest_rows(client, a, make_features(rng, 300, age_mean=60))
    await drift(client, a)
    alert_id = (await alerts(client, a))[0]["id"]

    url = f"/v1/alerts/{alert_id}/acknowledge"
    assert (await client.post(url, headers=key(b))).status_code == 401  # someone else's
    assert (await client.post(url, headers={"X-Admin-Key": "x"})).status_code == 401
    missing = "/v1/alerts/999999/acknowledge"
    assert (await client.post(missing, headers=ADMIN)).status_code == 404
    # Same answer for "does not exist" and "not yours": no probing.
    assert (await client.post(missing, headers=key(b))).status_code == 401
    assert (await client.post(url, headers=key(a))).status_code == 200


async def test_alert_listing_access_filters_and_paging(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    a = await create_model()
    b = await create_model()
    await ingest_rows(client, a, make_features(rng, 300, age_mean=60, plan_p=(0.1, 0.2, 0.7)))
    await drift(client, a)
    url = f"/v1/models/{a['id']}/alerts"
    assert (await client.get(url)).status_code == 401
    assert (await client.get(url, headers=key(b))).status_code == 401
    assert (await client.get(url, headers=key(a))).status_code == 200
    assert len(await alerts(client, a, limit=1)) == 1
    assert len(await alerts(client, a, limit=1, offset=1)) == 1
    assert await alerts(client, a, limit=1, offset=2) == []
    assert (await client.get(url, params={"state": "bogus"}, headers=ADMIN)).status_code == 422
    assert await alerts(client, b) == []


async def test_alert_resolves_when_feature_recovers(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    now = datetime.now(UTC)
    await ingest_rows(
        client, model, make_features(rng, 300, age_mean=60), timestamp=now - timedelta(hours=3)
    )
    await ingest_rows(client, model, make_features(rng, 300), timestamp=now - timedelta(minutes=10))

    bad = await drift(
        client, model, window_hours=1, as_of=(now - timedelta(hours=2, minutes=50)).isoformat()
    )
    assert bad["overall_status"] == "drift"
    assert [a["state"] for a in await alerts(client, model)] == ["open"]

    good = await drift(client, model, window_hours=1)
    assert good["overall_status"] == "ok"
    [alert] = await alerts(client, model)
    assert alert["state"] == "resolved" and alert["resolved_at"] is not None
    assert await alerts(client, model, state="open") == []

    # A new episode opens a *new* alert rather than reviving the resolved one.
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    await drift(client, model, window_hours=1)
    got = await alerts(client, model)
    assert len(got) == 2 and sorted(a["state"] for a in got) == ["open", "resolved"]


async def test_insufficient_data_leaves_alerts_alone(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator
) -> None:
    model = await create_model()
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    await drift(client, model)
    # An empty window (no traffic an hour ago) must not close the alert.
    await drift(
        client, model, window_hours=1, as_of=(datetime.now(UTC) - timedelta(hours=30)).isoformat()
    )
    assert [a["state"] for a in await alerts(client, model)] == ["open"]


# -------------------------------------------------------- escalation (service level)


def _res(status: DriftStatus) -> FeatureDriftResult:
    return FeatureDriftResult(
        feature_type=FeatureType.NUMERIC, status=status, psi=0.3, ks_stat=0.4, ks_pvalue=1e-9,
        wasserstein=2.0, chi2_stat=None, chi2_pvalue=None, reference_size=1000, current_size=500,
        missing_rate=0.0, out_of_range_rate=0.0,
    )  # fmt: skip


def _report(model: MLModel, status: DriftStatus) -> DriftReport:
    now = utcnow()
    return DriftReport(
        model_id=model.id, feature_name="age", feature_type="numeric", status=status.value,
        psi_score=0.3, reference_size=1000, current_size=500, window_start=now, window_end=now,
        created_at=now,
    )  # fmt: skip


async def test_escalation_supersedes_warning_alert(
    create_model: CreateModel, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    created = await create_model(with_reference=False)
    async with sessionmaker() as s:
        model = await s.get(MLModel, __import__("uuid").UUID(created["id"]))
        assert model is not None

        async def step(status: DriftStatus) -> list[Alert]:
            rep = _report(model, status)
            s.add(rep)
            await s.flush()
            new = await sync_alerts(
                s, model, [(rep, _res(status))], webhook_configured=False, now=utcnow()
            )
            await s.commit()
            return new

        assert len(await step(DriftStatus.WARNING)) == 1
        assert await step(DriftStatus.WARNING) == []  # same severity: bump only
        escalated = await step(DriftStatus.DRIFT)
        assert len(escalated) == 1 and escalated[0].severity == "drift"
        assert await step(DriftStatus.WARNING) == []  # de-escalation keeps the drift alert
        rows = (await s.scalars(select(Alert).order_by(Alert.id))).all()
        assert [(a.severity, a.state, a.occurrences) for a in rows] == [
            ("warning", "resolved", 2),
            ("drift", "open", 2),
        ]
        assert await step(DriftStatus.OK) == []
        assert {a.state for a in (await s.scalars(select(Alert))).all()} == {"resolved"}


# ------------------------------------------------------------------------- webhooks


@pytest.fixture
async def hook(app: FastAPI) -> AsyncIterator[dict[str, Any]]:
    """Replace the webhook HTTP client with a mock; ``codes`` scripts the responses."""
    state: dict[str, Any] = {"calls": [], "codes": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"].append(request)
        code = state["codes"].pop(0) if state["codes"] else 200
        if code == "boom":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(code)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.webhook_http = client
    yield state
    await client.aclose()


async def _drifted_model(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, **overrides: Any
) -> dict[str, Any]:
    model = await create_model(**overrides)
    await ingest_rows(client, model, make_features(rng, 300, age_mean=60))
    await drift(client, model)
    return model


async def test_webhook_delivered(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any],
    settings: Settings,
) -> None:  # fmt: skip
    settings.webhook_signing_secret = SecretStr("s3cret")
    model = await _drifted_model(client, create_model, rng, webhook_url="https://hooks.test/dg")
    assert model["webhook_url"] == "https://hooks.test/dg"

    [call] = hook["calls"]
    assert str(call.url) == "https://hooks.test/dg"
    body = json.loads(call.content)
    assert body["event"] == "drift.alert"
    assert body["model"] == {"id": model["id"], "name": model["name"], "version": "1.0.0"}
    assert body["alert"]["feature_name"] == "age" and body["alert"]["severity"] == "drift"
    assert call.headers["x-driftguard-event"] == "drift.alert"
    assert call.headers["x-driftguard-signature"] == sign("s3cret", call.content)
    [alert] = await alerts(client, model)
    assert alert["webhook_status"] == "delivered"
    assert alert["webhook_attempts"] == 1 and alert["webhook_delivered_at"] is not None


async def test_webhook_not_repeated_for_ongoing_alert(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any]
) -> None:
    model = await _drifted_model(client, create_model, rng, webhook_url="https://hooks.test/dg")
    await drift(client, model)
    await drift(client, model)
    assert len(hook["calls"]) == 1


async def test_webhook_retries_then_succeeds(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any]
) -> None:
    hook["codes"] = [503]
    model = await _drifted_model(client, create_model, rng, webhook_url="https://hooks.test/dg")
    assert len(hook["calls"]) == 2
    [alert] = await alerts(client, model)
    assert alert["webhook_status"] == "delivered" and alert["webhook_attempts"] == 2


@pytest.mark.parametrize("codes", [[500, 500], ["boom", "boom"], [404, 404]])
async def test_webhook_failure_is_recorded_and_never_breaks_drift(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any],
    codes: list[Any],
) -> None:  # fmt: skip
    hook["codes"] = codes
    model = await _drifted_model(client, create_model, rng, webhook_url="https://hooks.test/dg")
    [alert] = await alerts(client, model)
    assert alert["webhook_status"] == "failed"
    assert alert["webhook_attempts"] == 2
    assert alert["webhook_last_error"]
    assert alert["state"] == "open"  # the alert itself is unaffected


async def test_global_webhook_fallback(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any],
    settings: Settings,
) -> None:  # fmt: skip
    settings.alert_webhook_url = "https://global.test/hook"
    model = await _drifted_model(client, create_model, rng)
    assert [str(c.url) for c in hook["calls"]] == ["https://global.test/hook"]
    assert (await alerts(client, model))[0]["webhook_status"] == "delivered"


async def test_model_webhook_overrides_global(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any],
    settings: Settings,
) -> None:  # fmt: skip
    settings.alert_webhook_url = "https://global.test/hook"
    await _drifted_model(client, create_model, rng, webhook_url="https://mine.test/hook")
    assert [str(c.url) for c in hook["calls"]] == ["https://mine.test/hook"]


async def test_private_targets_blocked_when_not_allowed(
    client: AsyncClient, create_model: CreateModel, rng: np.random.Generator, hook: dict[str, Any],
    settings: Settings,
) -> None:  # fmt: skip
    settings.webhook_allow_private_hosts = False
    model = await _drifted_model(client, create_model, rng, webhook_url="http://127.0.0.1:9/x")
    assert hook["calls"] == []
    [alert] = await alerts(client, model)
    assert alert["webhook_status"] == "failed"
    assert "non-public" in alert["webhook_last_error"]
    assert alert["webhook_attempts"] == 1  # no pointless retries


async def test_invalid_webhook_url_rejected(client: AsyncClient) -> None:
    for bad in ("ftp://x.test/hook", "not a url", "javascript:alert(1)"):
        body = {
            "name": "w", "version": "1", "webhook_url": bad,
            "feature_schema": [{"name": "age", "type": "numeric"}],
        }  # fmt: skip
        assert (await client.post("/v1/models", json=body, headers=ADMIN)).status_code == 422


async def test_check_target_unit() -> None:
    await check_target("https://example.com/x", allow_private=True)
    await check_target("http://localhost:9/x", allow_private=True)
    for bad in (
        "http://127.0.0.1/x",
        "http://[::1]/x",
        "http://10.1.2.3/x",
        "http://169.254.169.254/",
    ):
        with pytest.raises(BlockedTargetError):
            await check_target(bad, allow_private=False)
    with pytest.raises(BlockedTargetError):
        await check_target("file:///etc/passwd", allow_private=True)


# ------------------------------------------------------------------------- scheduler


async def test_scheduler_cycle_evaluates_models_and_raises_alerts(
    app: FastAPI, client: AsyncClient, create_model: CreateModel, rng: np.random.Generator,
    hook: dict[str, Any],
) -> None:  # fmt: skip
    sick = await create_model(webhook_url="https://hooks.test/dg")
    await create_model(with_reference=False)  # skipped: nothing to compare against
    await ingest_rows(client, sick, make_features(rng, 300, age_mean=60))

    assert await run_evaluation_cycle(app) == 1
    [alert] = await alerts(client, sick)
    assert alert["feature_name"] == "age" and alert["webhook_status"] == "delivered"
    history = (await client.get(f"/v1/models/{sick['id']}/drift/history", headers=ADMIN)).json()
    assert {s["feature_name"] for s in history["series"]} == {"age", "plan"}

    assert await run_evaluation_cycle(app) == 1
    assert (await alerts(client, sick))[0]["occurrences"] == 2


async def test_alert_read_schema_roundtrip() -> None:
    now = utcnow()
    a = Alert(
        id=1, model_id=__import__("uuid").uuid4(), feature_name="f", severity="drift", message="m",
        details={}, window_end=now, occurrences=1, created_at=now, last_seen_at=now,
        webhook_status="disabled", webhook_attempts=0,
    )  # fmt: skip
    assert AlertRead.model_validate(a).state == "open"
    a.acknowledged_at = now
    assert AlertRead.model_validate(a).state == "acknowledged"
    a.resolved_at = now
    assert AlertRead.model_validate(a).state == "resolved"
