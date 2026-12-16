import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from typing import Any

import httpx
import pytest
from driftguard import RegisteredModel

from simulator import run as sim
from simulator.run import SimConfig, SimulationError, run_simulation, verify

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


class FakeDriftGuard:
    """Just enough of the DriftGuard API; drift status is decided by ``rule``."""

    def __init__(self, rule: Callable[[int, list[dict[str, Any]]], dict[str, str]] | None = None):
        self.rule = rule or (lambda tick, recs: {})
        self.registered: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []
        self.drift_calls: list[dict[str, str]] = []
        self.fail_register: int | None = None
        self.fail_drift: int | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if method == "POST" and path == "/v1/models":
            if self.fail_register:
                return httpx.Response(self.fail_register, json={"detail": "nope"})
            self.registered = json.loads(request.content)
            return httpx.Response(
                201,
                json={
                    "id": "m-1", "name": self.registered["name"],
                    "version": self.registered["version"], "api_key": "dg_k",
                    "reference_features": sorted(self.registered["reference_data"]),
                },
            )  # fmt: skip
        if method == "POST" and path == "/v1/ingest":
            assert request.headers["x-api-key"] == "dg_k"
            self.records += json.loads(request.content)["predictions"]
            return httpx.Response(201, json={"accepted": 1})
        if method == "GET" and path == "/v1/models/m-1/drift":
            if self.fail_drift:
                return httpx.Response(self.fail_drift, json={"detail": "boom"})
            self.drift_calls.append(dict(request.url.params))
            tick = len(self.drift_calls)
            statuses = self.rule(tick, self.records)
            reports = [
                {
                    "feature_name": f, "status": s, "psi_score": 0.5,
                    "missing_rate": None, "out_of_range_rate": None,
                }
                for f, s in statuses.items()
            ]  # fmt: skip
            worst = max(statuses.values(), key=lambda s: sim.SEVERITY[s], default="ok")
            return httpx.Response(200, json={"overall_status": worst, "reports": reports})
        if path == "/v1/models/m-1/alerts":
            return httpx.Response(200, json=self.alerts())
        if path == "/v1/models/m-1/overview":
            return httpx.Response(
                200,
                json={
                    "total_predictions": len(self.records), "features_monitored": 7,
                    "avg_latency_ms": 20.0, "p95_latency_ms": 35.0, "drift_status": "ok",
                    "active_alerts": {"total": 0, "warning": 0, "drift": 0},
                },
            )  # fmt: skip
        return httpx.Response(404, json={"detail": path})

    def alerts(self) -> list[dict[str, Any]]:
        return []


def cfg(**kw: Any) -> SimConfig:
    base: dict[str, Any] = {
        "ticks": 2,
        "rows": 20,
        "reference_rows": 300,
        "scenarios": ("baseline", "gradual"),
    }
    return SimConfig(**{**base, **kw})


def run(fake: FakeDriftGuard, config: SimConfig) -> tuple[sim.Report, list[str]]:
    lines: list[str] = []
    report = run_simulation(config, transport=httpx.MockTransport(fake), out=lines.append, now=NOW)
    return report, lines


def test_registers_model_with_reference_and_streams_all_ticks() -> None:
    fake = FakeDriftGuard(lambda t, r: {"income": "ok"})
    report, lines = run(fake, cfg(webhook_url="http://hook.test/x"))
    reg = fake.registered
    assert reg["name"] == "credit-risk" and reg["version"].startswith("sim-")
    assert {f["name"] for f in reg["feature_schema"]} == {
        "income",
        "debt_to_income",
        "credit_score",
        "loan_amount",
        "employment_type",
        "loan_purpose",
    }
    assert reg["webhook_url"] == "http://hook.test/x"
    assert len(reg["reference_data"]["__prediction__"]) == 300
    assert len(fake.records) == 2 * 2 * 20 == report.sent and report.lost == 0
    assert len(report.ticks) == 4 and len(fake.drift_calls) == 4
    assert any("credit-risk" in line for line in lines)


def test_virtual_timeline_ends_now_and_windows_are_hourly() -> None:
    fake = FakeDriftGuard(lambda t, r: {"income": "ok"})
    run(fake, cfg())
    ends = [datetime.fromisoformat(c["as_of"]) for c in fake.drift_calls]
    assert ends[-1] == NOW
    assert [b - a for a, b in pairwise(ends)] == [timedelta(hours=1)] * 3
    assert all(c["window_hours"] == "1" for c in fake.drift_calls)
    stamps = sorted(datetime.fromisoformat(r["timestamp"]) for r in fake.records)
    assert stamps[0] >= NOW - timedelta(hours=4) and stamps[-1] <= NOW  # nothing in the future
    # every record falls inside the window that is evaluated right after it is sent
    first_window = [s for s in stamps if s < ends[0]]
    assert len(first_window) == 20


def test_records_carry_latency_and_a_probability() -> None:
    fake = FakeDriftGuard()
    run(fake, cfg(scenarios=("baseline",)))
    assert all(0 < r["prediction"] < 1 and r["latency_ms"] > 0 for r in fake.records)
    assert {"income", "loan_purpose"} <= set(fake.records[0]["features"])


def test_scenario_regimes_actually_reach_the_wire() -> None:
    fake = FakeDriftGuard()
    run(fake, cfg(ticks=3, rows=200, scenarios=("baseline", "sudden", "quality")))
    per = 3 * 200
    base, sudden, quality = (fake.records[i * per : (i + 1) * per] for i in range(3))

    def purposes(recs: list[dict[str, Any]]) -> list[str]:
        return [r["features"]["loan_purpose"] for r in recs]

    assert "crypto_trading" not in purposes(base)
    assert purposes(sudden).count("crypto_trading") > 0.2 * per
    nulls = sum(r["features"]["income"] is None for r in quality)
    assert nulls > 0.15 * per and sum(r["features"]["income"] is None for r in base) == 0


def test_same_seed_gives_identical_traffic() -> None:
    a, b = FakeDriftGuard(), FakeDriftGuard()
    run(a, cfg(seed=11))
    run(b, cfg(seed=11))

    def strip(recs: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
        return [(r["features"], r["prediction"]) for r in recs]

    assert strip(a.records) == strip(b.records)


def test_registration_and_evaluation_failures_become_simulation_errors() -> None:
    bad = FakeDriftGuard()
    bad.fail_register = 409
    with pytest.raises(SimulationError, match="could not register"):
        run(bad, cfg())
    bad2 = FakeDriftGuard()
    bad2.fail_drift = 500
    with pytest.raises(SimulationError, match="drift evaluation failed"):
        run(bad2, cfg())
    with pytest.raises(SimulationError, match="no scenarios"):
        run(FakeDriftGuard(), cfg(scenarios=()))


def _all_good(tick: int, _: list[dict[str, Any]]) -> dict[str, str]:
    return {f: "drift" for f in ("income", "debt_to_income", "credit_score", "loan_purpose",
                                 "loan_amount", "__prediction__")}  # fmt: skip


def test_verify_detects_false_drift_in_baseline() -> None:
    fake = FakeDriftGuard(_all_good)
    report, _ = run(fake, cfg(scenarios=("baseline",)))
    checks = verify(report, cfg(scenarios=("baseline",)))
    failing = [c for c in checks if not c.ok]
    assert "baseline: no false DRIFT" in {c.name for c in failing}
    assert next(c for c in failing if c.name.startswith("baseline")).detail


def test_verify_passes_when_expectations_are_met() -> None:
    class Good(FakeDriftGuard):
        def alerts(self) -> list[dict[str, Any]]:
            feats = ("income", "debt_to_income")
            return [
                {"id": i, "feature_name": f, "severity": "drift", "state": "open",
                 "occurrences": 1, "message": "m"}
                for i, f in enumerate(feats, 1)
            ]  # fmt: skip

    def rule(tick: int, _: list[dict[str, Any]]) -> dict[str, str]:
        if tick <= 2:  # baseline windows
            return {"income": "ok", "credit_score": "ok", "__prediction__": "ok"}
        return {"income": "drift", "debt_to_income": "drift", "credit_score": "warning",
                "__prediction__": "warning"}  # fmt: skip

    fake = Good(rule)
    report, _ = run(fake, cfg())
    # server "stores" what was sent -> overview matches
    checks = verify(report, cfg())
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]


def test_verify_fails_when_drift_is_missed_or_alert_absent() -> None:
    fake = FakeDriftGuard(lambda t, r: {"income": "ok", "debt_to_income": "ok"})
    report, _ = run(fake, cfg())
    failed = {c.name for c in verify(report, cfg()) if not c.ok}
    assert "gradual: income reaches DRIFT" in failed
    assert "gradual: income has a drift alert" in failed


def test_print_summary_formats_alerts_overview_and_checks() -> None:
    fake = FakeDriftGuard(lambda t, r: {"income": "ok"})
    report, _ = run(fake, cfg(scenarios=("baseline",)))
    report.alerts = [
        {
            "id": 3,
            "severity": "drift",
            "state": "open",
            "occurrences": 2,
            "message": "income: drift",
        }
    ]
    out: list[str] = []
    sim.print_summary(report, verify(report, cfg(scenarios=("baseline",))), out.append)
    text = "\n".join(out)
    assert "#3" in text and "income: drift" in text and "p95 35.0 ms" in text
    assert "[PASS]" in text
    empty = sim.Report(model=report.model)
    out2: list[str] = []
    sim.print_summary(empty, None, out2.append)
    assert "(none)" in "\n".join(out2)


# --------------------------------------------------------------------------------- CLI


def test_cli_rejects_unknown_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert sim.main(["--scenarios", "baseline,bogus"]) == 2
    assert "bogus" in capsys.readouterr().err


def test_cli_reports_unreachable_server(capsys: pytest.CaptureFixture[str]) -> None:
    assert sim.main(["--api-url", "http://127.0.0.1:9"]) == 2
    assert "cannot reach DriftGuard" in capsys.readouterr().err


def test_cli_parses_options_and_maps_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[SimConfig] = []
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **k: httpx.Response(200, request=httpx.Request("GET", "http://x")),
    )

    def fake_run(config: SimConfig, **_: Any) -> sim.Report:
        seen.append(config)
        return sim.Report(model=RegisteredModel("i", "n", "v", "k", "http://x", ()))

    monkeypatch.setattr(sim, "run_simulation", fake_run)
    monkeypatch.setattr(sim, "verify", lambda r, c: [sim.Check("x", False)])
    argv = [
        "--api-url",
        "http://h:1/",
        "--speed",
        "slow",
        "--seed",
        "3",
        "--scenarios",
        "gradual",
        "--ticks",
        "2",
    ]
    assert sim.main(argv) == 0  # no --verify -> never fails on detections
    assert sim.main([*argv, "--verify"]) == 1
    c = seen[0]
    assert (c.api_url, c.speed, c.seed, c.scenarios, c.ticks) == (
        "http://h:1",
        "slow",
        3,
        ("gradual",),
        2,
    )

    def boom(config: SimConfig, **_: Any) -> sim.Report:
        raise SimulationError("x")

    monkeypatch.setattr(sim, "run_simulation", boom)
    assert sim.main(argv) == 2


def test_speed_presets_are_ordered() -> None:
    fast, normal, slow = (sim.SPEEDS[k] for k in ("fast", "normal", "slow"))
    assert fast.ticks < normal.ticks <= slow.ticks and fast.pause < normal.pause < slow.pause
    speed, chosen = sim.tick_plan(SimConfig(speed="fast", ticks=3, rows=10))
    assert (speed.ticks, speed.rows, len(chosen)) == (3, 10, 4)
