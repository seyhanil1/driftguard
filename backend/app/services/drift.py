from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import DriftReport, MLModel, PredictionLog, ReferenceDistribution
from app.db.types import utcnow
from app.engine.drift import (
    PREDICTION_FEATURE,
    CategoricalReference,
    DriftStatus,
    FeatureDriftResult,
    FeatureType,
    NumericReference,
    analyze_categorical,
    analyze_numeric,
    worst_status,
)
from app.schemas import DriftResponse, FeatureDriftRead
from app.services.alerts import sync_alerts
from app.services.references import schema_types


class NoReferenceError(Exception):
    """The model has no reference distribution to compare against."""


@dataclass(frozen=True, slots=True)
class DriftOutcome:
    response: DriftResponse
    new_alert_ids: list[int]


def analyze_feature(
    ftype: FeatureType, ref: ReferenceDistribution, values: list[Any], settings: Settings
) -> FeatureDriftResult:
    if ftype is FeatureType.NUMERIC:
        return analyze_numeric(
            NumericReference.from_storage(ref.histogram_bins, ref.summary_stats),
            values,
            settings.thresholds,
        )
    return analyze_categorical(
        CategoricalReference.from_storage(ref.histogram_bins, ref.summary_stats),
        values,
        settings.thresholds,
    )


async def load_references(session: AsyncSession, model_id: Any) -> dict[str, ReferenceDistribution]:
    rows = await session.scalars(
        select(ReferenceDistribution).where(ReferenceDistribution.model_id == model_id)
    )
    return {r.feature_name: r for r in rows.all()}


async def load_window(
    session: AsyncSession,
    model_id: Any,
    window_start: datetime,
    window_end: datetime,
    max_samples: int,
) -> list[tuple[dict[str, Any], Any]]:
    """Newest ``max_samples`` ``(features, prediction)`` pairs inside the window."""
    result = await session.execute(
        select(PredictionLog.features_json, PredictionLog.prediction)
        .where(
            PredictionLog.model_id == model_id,
            PredictionLog.timestamp >= window_start,
            PredictionLog.timestamp <= window_end,
        )
        .order_by(PredictionLog.timestamp.desc())
        .limit(max_samples)
    )
    return [(features, prediction) for features, prediction in result.all()]


def column_values(rows: list[tuple[dict[str, Any], Any]], feature: str) -> list[Any]:
    if feature == PREDICTION_FEATURE:
        return [prediction for _, prediction in rows]
    return [features.get(feature) for features, _ in rows]


def monitored_features(
    model: MLModel, refs: dict[str, ReferenceDistribution]
) -> list[tuple[str, FeatureType]]:
    """Schema features that have a reference, plus the prediction pseudo-feature if any."""
    out = [(n, t) for n, t in schema_types(model.feature_schema).items() if n in refs]
    pred_ref = refs.get(PREDICTION_FEATURE)
    if pred_ref is not None:
        out.append((PREDICTION_FEATURE, FeatureType(pred_ref.histogram_bins["type"])))
    return out


async def compute_drift(
    session: AsyncSession,
    model: MLModel,
    settings: Settings,
    *,
    window_hours: int,
    max_samples: int,
    persist: bool,
    as_of: datetime | None = None,
) -> DriftOutcome:
    """Compare the newest ``max_samples`` predictions of the window ``(as_of - window, as_of]``
    (``as_of`` defaults to now) with the reference distributions.

    With ``persist`` the per-feature results are stored as ``drift_reports`` and the alert
    state is updated (new alerts are returned so the caller can fire webhooks).
    """
    refs = await load_references(session, model.id)
    if not refs:
        raise NoReferenceError

    window_end = as_of or utcnow()
    window_start = window_end - timedelta(hours=window_hours)
    rows = await load_window(session, model.id, window_start, window_end, max_samples)

    results: list[tuple[str, FeatureDriftResult]] = [
        (name, analyze_feature(ftype, refs[name], column_values(rows, name), settings))
        for name, ftype in monitored_features(model, refs)
    ]
    without_reference = [n for n in schema_types(model.feature_schema) if n not in refs]

    now = utcnow()
    orm_rows = [
        DriftReport(
            model_id=model.id,
            feature_name=name,
            feature_type=res.feature_type.value,
            psi_score=res.psi,
            ks_stat=res.ks_stat,
            ks_pvalue=res.ks_pvalue,
            wasserstein_dist=res.wasserstein,
            chi2_stat=res.chi2_stat,
            chi2_pvalue=res.chi2_pvalue,
            status=res.status.value,
            reference_size=res.reference_size,
            current_size=res.current_size,
            missing_rate=res.missing_rate,
            out_of_range_rate=res.out_of_range_rate,
            window_start=window_start,
            window_end=window_end,
            created_at=now,
        )
        for name, res in results
    ]
    new_alert_ids: list[int] = []
    if persist:
        session.add_all(orm_rows)
        await session.flush()
        new_alerts = await sync_alerts(
            session,
            model,
            list(zip(orm_rows, [res for _, res in results], strict=True)),
            webhook_configured=bool(model.webhook_url or settings.alert_webhook_url),
            now=now,
        )
        await session.commit()
        new_alert_ids = [a.id for a in new_alerts]

    reports = [
        FeatureDriftRead(
            id=orm.id if persist else None,
            feature_name=name,
            feature_type=res.feature_type,
            status=res.status,
            psi_score=res.psi,
            ks_stat=res.ks_stat,
            ks_pvalue=res.ks_pvalue,
            wasserstein_dist=res.wasserstein,
            chi2_stat=res.chi2_stat,
            chi2_pvalue=res.chi2_pvalue,
            reference_size=res.reference_size,
            current_size=res.current_size,
            missing_rate=res.missing_rate,
            out_of_range_rate=res.out_of_range_rate,
        )
        for orm, (name, res) in zip(orm_rows, results, strict=True)
    ]
    response = DriftResponse(
        model_id=model.id,
        window_start=window_start,
        window_end=window_end,
        sample_count=len(rows),
        overall_status=(
            worst_status(r.status for r in reports) if reports else DriftStatus.INSUFFICIENT_DATA
        ),
        reports=reports,
        features_without_reference=without_reference,
    )
    return DriftOutcome(response, new_alert_ids)
