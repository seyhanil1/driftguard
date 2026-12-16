"""Live drift simulator for a fintech credit-risk model.

    python -m simulator.run --api-url http://127.0.0.1:8000 --speed fast

Registers a model through the ``driftguard`` SDK, uploads the reference distribution
(inputs + model outputs), then replays four scenarios as hourly traffic windows (virtual
time ends "now"; every window is evaluated right after it is ingested). Prints per-window
drift status, then the raised alerts and the dashboard overview.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np
from driftguard import (
    DriftGuardAdmin,
    DriftGuardClient,
    DriftGuardError,
    RegisteredModel,
)

from .generator import FEATURE_SCHEMA, CreditRiskGenerator, latency_ms, rows, score
from .scenarios import SCENARIO_KEYS, SCENARIOS, Scenario

PREDICTION = "__prediction__"
SEVERITY = {"insufficient_data": 0, "ok": 1, "warning": 2, "drift": 3}


@dataclass(frozen=True, slots=True)
class Speed:
    ticks: int  # hourly windows per scenario
    rows: int  # applications per window
    pause: float  # real seconds to wait between windows (for watching a dashboard)


SPEEDS = {
    "fast": Speed(ticks=6, rows=150, pause=0.0),
    "normal": Speed(ticks=10, rows=300, pause=0.25),
    "slow": Speed(ticks=12, rows=500, pause=1.0),
}


@dataclass(slots=True)
class SimConfig:
    api_url: str = "http://127.0.0.1:8000"
    admin_key: str = "dev-admin-key"
    speed: str = "fast"
    seed: int = 7
    model_name: str = "credit-risk"
    webhook_url: str | None = None
    scenarios: tuple[str, ...] = SCENARIO_KEYS
    ticks: int | None = None
    rows: int | None = None
    reference_rows: int = 5000


@dataclass(slots=True)
class TickResult:
    scenario: str
    tick: int
    window_end: datetime
    overall: str
    features: dict[str, dict[str, Any]]


@dataclass(slots=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(slots=True)
class Report:
    model: RegisteredModel
    ticks: list[TickResult] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    overview: dict[str, Any] = field(default_factory=dict)
    sent: int = 0
    lost: int = 0


class SimulationError(Exception):
    pass


def tick_plan(cfg: SimConfig) -> tuple[Speed, list[Scenario]]:
    base = SPEEDS[cfg.speed]
    speed = Speed(cfg.ticks or base.ticks, cfg.rows or base.rows, base.pause)
    chosen = [s for s in SCENARIOS if s.key in cfg.scenarios]
    return speed, chosen


def _worst_features(features: dict[str, dict[str, Any]]) -> str:
    flagged = sorted(
        ((n, f) for n, f in features.items() if f["status"] in ("warning", "drift")),
        key=lambda nf: (-SEVERITY[nf[1]["status"]], nf[0]),
    )
    parts = []
    for name, f in flagged[:4]:
        extra = f"psi {f['psi_score']:.2f}" if f.get("psi_score") is not None else "psi n/a"
        if f.get("missing_rate"):
            extra += f", missing {f['missing_rate']:.0%}"
        if f.get("out_of_range_rate"):
            extra += f", out-of-range {f['out_of_range_rate']:.0%}"
        parts.append(f"{name}[{f['status']}] ({extra})")
    return "; ".join(parts) if parts else "-"


def run_simulation(
    cfg: SimConfig,
    *,
    transport: httpx.BaseTransport | None = None,
    out: Callable[[str], None] = print,
    now: datetime | None = None,
) -> Report:
    speed, chosen = tick_plan(cfg)
    if not chosen:
        raise SimulationError("no scenarios selected")
    gen = CreditRiskGenerator(cfg.seed)
    live_gen = CreditRiskGenerator(cfg.seed + 1)  # independent stream for live traffic
    lat_rng = np.random.default_rng(cfg.seed + 2)

    # ------------------------------------------------------------ register + reference
    ref_cols = gen.sample(cfg.reference_rows)
    ref_pred = score(ref_cols)
    version = f"sim-{int(time.time())}"
    with DriftGuardAdmin(cfg.api_url, cfg.admin_key, transport=transport) as admin:
        try:
            model = admin.register_model(
                cfg.model_name,
                version,
                FEATURE_SCHEMA,
                reference=ref_cols,
                predictions=[float(p) for p in ref_pred],
                webhook_url=cfg.webhook_url,
            )
        except DriftGuardError as exc:
            raise SimulationError(f"could not register the model: {exc}") from exc
    out(f"model {cfg.model_name} v{version}  id={model.id}")
    out(
        f"reference: {cfg.reference_rows} applications, monitored: "
        f"{', '.join(model.reference_features)}"
    )

    # ----------------------------------------------------------------- replay traffic
    total_ticks = speed.ticks * len(chosen)
    end = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    start = end - timedelta(hours=total_ticks)
    report = Report(model=model)
    client: DriftGuardClient = model.client(
        batch_size=500, flush_interval=0.5, transport=transport, register_atexit=False
    )
    tick_no = 0
    try:
        for s_idx, scenario in enumerate(chosen, start=1):
            out(
                f"\n[{s_idx}/{len(chosen)}] {scenario.key}: {scenario.title} "
                f"({speed.ticks} windows x {speed.rows} rows)\n    {scenario.description}"
            )
            for i in range(speed.ticks):
                t0 = start + timedelta(hours=tick_no)
                t1 = t0 + timedelta(hours=1)
                regime = scenario.regime_at((i + 1) / speed.ticks)
                cols = live_gen.sample(speed.rows, regime)
                preds = score(cols)
                lats = latency_ms(lat_rng, speed.rows, scenario.latency_factor)
                for j, feats in enumerate(rows(cols)):
                    client.log_prediction(
                        feats,
                        float(preds[j]),
                        latency_ms=float(lats[j]),
                        timestamp=t0 + timedelta(hours=(j + 0.5) / speed.rows),
                    )
                if not client.flush(60):
                    out("    warning: ingest backlog did not drain within 60 s")
                try:
                    drift = client.get_drift(window_hours=1, as_of=t1)
                except DriftGuardError as exc:
                    raise SimulationError(f"drift evaluation failed: {exc}") from exc
                result = TickResult(
                    scenario=scenario.key,
                    tick=i + 1,
                    window_end=t1,
                    overall=drift["overall_status"],
                    features={r["feature_name"]: r for r in drift["reports"]},
                )
                report.ticks.append(result)
                out(
                    f"  window {i + 1:>2}/{speed.ticks}  {result.overall.upper():<17} "
                    f"{_worst_features(result.features)}"
                )
                tick_no += 1
                if speed.pause:
                    time.sleep(speed.pause)
        report.alerts = client.list_alerts()
        report.overview = client.get_overview(window_hours=total_ticks + 1)
        stats = client.stats
        report.sent, report.lost = stats.sent, stats.failed + stats.dropped
    except DriftGuardError as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        client.close()
    return report


def verify(report: Report, cfg: SimConfig) -> list[Check]:
    """Did the monitoring system see what each scenario was designed to cause?"""
    _, chosen = tick_plan(cfg)
    checks: list[Check] = []
    for sc in chosen:
        ticks = [t for t in report.ticks if t.scenario == sc.key]

        def reached(feature: str, level: str, ticks: list[TickResult] = ticks) -> bool:
            return any(
                SEVERITY[t.features[feature]["status"]] >= SEVERITY[level]
                for t in ticks
                if feature in t.features
            )

        if sc.must_stay_below_drift:
            bad = sorted(
                {n for t in ticks for n, f in t.features.items() if f["status"] == "drift"}
            )
            checks.append(
                Check(f"{sc.key}: no false DRIFT", not bad, f"drifting: {bad}" if bad else "")
            )
        for feat in sc.must_reach_drift:
            checks.append(Check(f"{sc.key}: {feat} reaches DRIFT", reached(feat, "drift")))
            has_alert = any(
                a["feature_name"] == feat and a["severity"] == "drift" for a in report.alerts
            )
            checks.append(Check(f"{sc.key}: {feat} has a drift alert", has_alert))
        for feat in sc.must_reach_warning:
            checks.append(Check(f"{sc.key}: {feat} reaches WARNING+", reached(feat, "warning")))
    checks.append(Check("no predictions lost by the SDK", report.lost == 0, f"lost={report.lost}"))
    total = report.overview.get("total_predictions")
    checks.append(
        Check(
            "server stored every sent prediction", total == report.sent, f"{total} vs {report.sent}"
        )
    )
    return checks


def print_summary(
    report: Report, checks: Sequence[Check] | None, out: Callable[[str], None]
) -> None:
    out("\n=== alerts raised ===")
    if not report.alerts:
        out("  (none)")
    for a in sorted(report.alerts, key=lambda a: a["id"]):
        out(
            f"  #{a['id']:<3} {a['severity']:<7} {a['state']:<12} "
            f"x{a['occurrences']:<2} {a['message']}"
        )
    ov = report.overview
    if ov:
        lat = ov.get("avg_latency_ms"), ov.get("p95_latency_ms")
        out("\n=== dashboard overview ===")
        out(
            f"  predictions: {ov['total_predictions']}  "
            f"features monitored: {ov['features_monitored']}"
        )
        if lat[0] is not None:
            out(f"  latency: avg {lat[0]:.1f} ms, p95 {lat[1]:.1f} ms")
        aa = ov["active_alerts"]
        out(
            f"  drift status: {ov['drift_status']}  active alerts: {aa['total']} "
            f"(warning {aa['warning']}, drift {aa['drift']})"
        )
    if checks is not None:
        out("\n=== verification ===")
        for c in checks:
            out(
                f"  [{'PASS' if c.ok else 'FAIL'}] {c.name}"
                + (f"  ({c.detail})" if c.detail else "")
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m simulator.run", description=__doc__.split("\n")[0])
    p.add_argument(
        "--api-url", default=os.environ.get("DRIFTGUARD_API_URL", "http://127.0.0.1:8000")
    )
    p.add_argument("--admin-key", default=os.environ.get("DRIFTGUARD_ADMIN_KEY", "dev-admin-key"))
    p.add_argument("--speed", choices=sorted(SPEEDS), default="fast")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model-name", default="credit-risk")
    p.add_argument("--webhook-url", default=None, help="alert webhook registered on the model")
    p.add_argument(
        "--scenarios",
        default=",".join(SCENARIO_KEYS),
        help=f"comma list of: {', '.join(SCENARIO_KEYS)}",
    )
    p.add_argument("--ticks", type=int, default=None, help="windows per scenario (override)")
    p.add_argument("--rows", type=int, default=None, help="applications per window (override)")
    p.add_argument(
        "--verify", action="store_true", help="exit 1 if expected detections are missing"
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    keys = tuple(k.strip() for k in args.scenarios.split(",") if k.strip())
    unknown = [k for k in keys if k not in SCENARIO_KEYS]
    if unknown:
        print(f"unknown scenario(s): {unknown}; choose from {list(SCENARIO_KEYS)}", file=sys.stderr)
        return 2
    cfg = SimConfig(
        api_url=args.api_url.rstrip("/"),
        admin_key=args.admin_key,
        speed=args.speed,
        seed=args.seed,
        model_name=args.model_name,
        webhook_url=args.webhook_url,
        scenarios=keys,
        ticks=args.ticks,
        rows=args.rows,
    )
    try:
        httpx.get(f"{cfg.api_url}/health/live", timeout=5).raise_for_status()
    except httpx.HTTPError as exc:
        print(f"cannot reach DriftGuard at {cfg.api_url}: {exc}", file=sys.stderr)
        return 2
    print(f"DriftGuard credit-risk simulator -> {cfg.api_url}  (speed={cfg.speed})")
    try:
        report = run_simulation(cfg)
    except SimulationError as exc:
        print(f"simulation failed: {exc}", file=sys.stderr)
        return 2
    checks = verify(report, cfg) if args.verify else None
    print_summary(report, checks, print)
    if checks is not None and not all(c.ok for c in checks):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
