from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Alert, DriftReport, MLModel
from app.engine.drift import DriftStatus, FeatureDriftResult

_SEVERITY_RANK = {"warning": 1, "drift": 2}


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3g}"


def build_message(feature: str, res: FeatureDriftResult) -> str:
    parts = [f"PSI {_fmt(res.psi)}"]
    if res.ks_pvalue is not None:
        parts.append(f"KS p={_fmt(res.ks_pvalue)}")
    if res.chi2_pvalue is not None:
        parts.append(f"chi2 p={_fmt(res.chi2_pvalue)}")
    if res.missing_rate:
        parts.append(f"missing {res.missing_rate:.0%}")
    if res.out_of_range_rate:
        parts.append(f"out-of-range {res.out_of_range_rate:.0%}")
    return f"{feature}: {res.status.value} ({', '.join(parts)})"[:512]


def _details(report: DriftReport) -> dict[str, Any]:
    return {
        "status": report.status,
        "feature_type": report.feature_type,
        "psi_score": report.psi_score,
        "ks_stat": report.ks_stat,
        "ks_pvalue": report.ks_pvalue,
        "wasserstein_dist": report.wasserstein_dist,
        "chi2_stat": report.chi2_stat,
        "chi2_pvalue": report.chi2_pvalue,
        "missing_rate": report.missing_rate,
        "out_of_range_rate": report.out_of_range_rate,
        "reference_size": report.reference_size,
        "current_size": report.current_size,
    }


async def sync_alerts(
    session: AsyncSession,
    model: MLModel,
    evaluated: Sequence[tuple[DriftReport, FeatureDriftResult]],
    *,
    webhook_configured: bool,
    now: datetime,
) -> list[Alert]:
    """Apply one evaluation to the model's alerts; return the alerts newly opened.

    Per feature:
      * WARNING/DRIFT, no unresolved alert        -> open one
      * WARNING/DRIFT, same-or-higher open alert  -> bump ``occurrences`` (no re-notify)
      * DRIFT while only a WARNING alert is open  -> resolve it, open a DRIFT alert
      * OK                                        -> resolve unresolved alerts
      * INSUFFICIENT_DATA                         -> leave untouched
    """
    unresolved: dict[str, Alert] = {}
    rows = await session.scalars(
        select(Alert)
        .where(Alert.model_id == model.id, Alert.resolved_at.is_(None))
        .order_by(Alert.id)  # later rows overwrite earlier ones: newest wins
    )
    stale: list[Alert] = []
    for alert in rows.all():
        if alert.feature_name in unresolved:
            stale.append(unresolved[alert.feature_name])
        unresolved[alert.feature_name] = alert
    for alert in stale:  # defensive: at most one unresolved alert per feature
        alert.resolved_at = now

    created: list[Alert] = []
    for report, res in evaluated:
        current = unresolved.get(report.feature_name)
        if res.status is DriftStatus.OK:
            if current is not None:
                current.resolved_at = now
            continue
        if res.status not in (DriftStatus.WARNING, DriftStatus.DRIFT):
            continue
        severity = res.status.value
        if current is not None and _SEVERITY_RANK[current.severity] >= _SEVERITY_RANK[severity]:
            current.occurrences += 1
            current.last_seen_at = now
            current.window_end = report.window_end
            current.drift_report_id = report.id
            current.details = _details(report)
            continue
        if current is not None:  # escalation: supersede the lower-severity alert
            current.resolved_at = now
        alert = Alert(
            model_id=model.id,
            drift_report_id=report.id,
            feature_name=report.feature_name,
            severity=severity,
            message=build_message(report.feature_name, res),
            details=_details(report),
            window_end=report.window_end,
            occurrences=1,
            created_at=now,
            last_seen_at=now,
            webhook_status="pending" if webhook_configured else "disabled",
            webhook_attempts=0,
        )
        session.add(alert)
        created.append(alert)
    await session.flush()
    return created
