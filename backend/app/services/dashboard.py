"""Read models that feed the dashboard: overview, drift history, feature distributions."""

import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache import Cache
from app.config import Settings
from app.db.models import Alert, DriftReport, MLModel, PredictionLog, ReferenceDistribution
from app.db.types import utcnow
from app.engine.drift import (
    MISSING_CATEGORY,
    CategoricalReference,
    DriftStatus,
    FeatureType,
    NumericReference,
    bin_counts,
    categorical_counts,
    clean_numeric,
    worst_status,
)
from app.schemas import (
    ActiveAlerts,
    CategoryBin,
    DistributionResponse,
    DriftHistoryResponse,
    FeatureHistory,
    HistoryPoint,
    LatestDrift,
    LatestFeatureStatus,
    NumericBin,
    OverviewResponse,
)
from app.services.drift import column_values, load_references, load_window

MAX_LATENCY_ROWS = 200_000
OTHER_CATEGORY = "__other__"


# ---------------------------------------------------------------------------- overview


async def _traffic_stats(session: AsyncSession, model: MLModel, since: datetime) -> dict[str, Any]:
    total, first, last = (
        await session.execute(
            select(
                func.count(), func.min(PredictionLog.timestamp), func.max(PredictionLog.timestamp)
            ).where(PredictionLog.model_id == model.id)
        )
    ).one()
    in_window = await session.scalar(
        select(func.count()).where(
            PredictionLog.model_id == model.id, PredictionLog.timestamp >= since
        )
    )
    latencies = (
        await session.scalars(
            select(PredictionLog.latency_ms)
            .where(
                PredictionLog.model_id == model.id,
                PredictionLog.timestamp >= since,
                PredictionLog.latency_ms.is_not(None),
            )
            .limit(MAX_LATENCY_ROWS)
        )
    ).all()
    arr = np.asarray([x for x in latencies if x is not None], dtype=np.float64)
    return {
        "total": int(total),
        "window": int(in_window or 0),
        "first": first.isoformat() if first else None,
        "last": last.isoformat() if last else None,
        "avg": float(arr.mean()) if arr.size else None,
        "p95": float(np.percentile(arr, 95)) if arr.size else None,
    }


async def latest_feature_reports(session: AsyncSession, model_id: Any) -> list[DriftReport]:
    """Newest report per feature (by window_end, then id)."""
    ranked = (
        select(
            DriftReport.id,
            func.row_number()
            .over(
                partition_by=DriftReport.feature_name,
                order_by=(DriftReport.window_end.desc(), DriftReport.id.desc()),
            )
            .label("rn"),
        )
        .where(DriftReport.model_id == model_id)
        .subquery()
    )
    rows = await session.scalars(
        select(DriftReport)
        .join(ranked, DriftReport.id == ranked.c.id)
        .where(ranked.c.rn == 1)
        .order_by(DriftReport.feature_name)
    )
    return list(rows.all())


async def build_overview(
    session: AsyncSession,
    cache: Cache,
    settings: Settings,
    model: MLModel,
    window_hours: int,
) -> OverviewResponse:
    now = utcnow()
    key = f"overview:{model.id}:{window_hours}"
    cached = await cache.get(key) if settings.overview_cache_ttl_seconds > 0 else None
    if cached is not None:
        traffic = json.loads(cached)
    else:
        traffic = await _traffic_stats(session, model, now - timedelta(hours=window_hours))
        await cache.set(key, json.dumps(traffic), settings.overview_cache_ttl_seconds)

    reports = await latest_feature_reports(session, model.id)
    latest: LatestDrift | None = None
    if reports:
        newest = max(reports, key=lambda r: (r.window_end, r.id))
        latest = LatestDrift(
            status=worst_status(DriftStatus(r.status) for r in reports),
            window_start=newest.window_start,
            window_end=newest.window_end,
            evaluated_at=max(r.created_at for r in reports),
            features=[
                LatestFeatureStatus(
                    feature_name=r.feature_name,
                    feature_type=FeatureType(r.feature_type),
                    status=DriftStatus(r.status),
                    psi_score=r.psi_score,
                    ks_pvalue=r.ks_pvalue,
                    chi2_pvalue=r.chi2_pvalue,
                    wasserstein_dist=r.wasserstein_dist,
                    missing_rate=r.missing_rate,
                    out_of_range_rate=r.out_of_range_rate,
                )
                for r in reports
            ],
        )

    alert_rows = await session.execute(
        select(Alert.severity, func.count())
        .where(
            Alert.model_id == model.id,
            Alert.acknowledged_at.is_(None),
            Alert.resolved_at.is_(None),
        )
        .group_by(Alert.severity)
    )
    counts: dict[str, int] = {severity: int(n) for severity, n in alert_rows.all()}
    monitored = await session.scalar(
        select(func.count()).where(ReferenceDistribution.model_id == model.id)
    )
    return OverviewResponse(
        model_id=model.id,
        name=model.name,
        version=model.version,
        window_hours=window_hours,
        total_predictions=traffic["total"],
        window_predictions=traffic["window"],
        first_prediction_at=traffic["first"],
        last_prediction_at=traffic["last"],
        avg_latency_ms=traffic["avg"],
        p95_latency_ms=traffic["p95"],
        features_monitored=int(monitored or 0),
        latest_drift=latest,
        drift_status=latest.status if latest else DriftStatus.INSUFFICIENT_DATA,
        active_alerts=ActiveAlerts(
            total=sum(counts.values()),
            warning=counts.get("warning", 0),
            drift=counts.get("drift", 0),
        ),
    )


# ----------------------------------------------------------------------------- history


async def build_history(
    session: AsyncSession,
    model: MLModel,
    *,
    hours: int,
    feature: str | None,
    limit_per_feature: int,
) -> DriftHistoryResponse:
    since = utcnow() - timedelta(hours=hours)
    stmt = (
        select(DriftReport)
        .where(DriftReport.model_id == model.id, DriftReport.window_end >= since)
        .order_by(DriftReport.window_end, DriftReport.id)
    )
    if feature is not None:
        stmt = stmt.where(DriftReport.feature_name == feature)
    by_feature: dict[str, list[DriftReport]] = defaultdict(list)
    for row in (await session.scalars(stmt)).all():
        by_feature[row.feature_name].append(row)
    series = [
        FeatureHistory(
            feature_name=name,
            feature_type=FeatureType(rows[0].feature_type),
            points=[
                HistoryPoint(
                    window_start=r.window_start,
                    window_end=r.window_end,
                    evaluated_at=r.created_at,
                    status=DriftStatus(r.status),
                    psi_score=r.psi_score,
                    ks_stat=r.ks_stat,
                    ks_pvalue=r.ks_pvalue,
                    wasserstein_dist=r.wasserstein_dist,
                    chi2_stat=r.chi2_stat,
                    chi2_pvalue=r.chi2_pvalue,
                    missing_rate=r.missing_rate,
                    out_of_range_rate=r.out_of_range_rate,
                    current_size=r.current_size,
                )
                for r in rows[-limit_per_feature:]
            ],
        )
        for name, rows in sorted(by_feature.items())
    ]
    return DriftHistoryResponse(model_id=model.id, since=since, series=series)


# ------------------------------------------------------------------------ distribution


class FeatureNotMonitoredError(Exception):
    pass


def _fractions(counts: list[int]) -> list[float | None]:
    total = sum(counts)
    return [c / total if total else None for c in counts]


def _numeric_current_summary(data: np.ndarray[Any, np.dtype[np.float64]]) -> dict[str, Any]:
    if data.size == 0:
        return {"count": 0}
    q = np.quantile(data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std()),
        "min": float(data.min()),
        "max": float(data.max()),
        "quantiles": dict(
            zip(
                ("p01", "p05", "p25", "p50", "p75", "p95", "p99"),
                (float(x) for x in q),
                strict=True,
            )
        ),
    }


async def build_distribution(
    session: AsyncSession,
    model: MLModel,
    feature: str,
    *,
    window_start: datetime,
    window_end: datetime,
    max_samples: int,
    max_categories: int,
) -> DistributionResponse:
    refs = await load_references(session, model.id)
    ref = refs.get(feature)
    if ref is None:
        raise FeatureNotMonitoredError(feature)
    rows = await load_window(session, model.id, window_start, window_end, max_samples)
    values = column_values(rows, feature)
    base: dict[str, Any] = {
        "model_id": model.id,
        "feature_name": feature,
        "window_start": window_start,
        "window_end": window_end,
    }

    if ref.histogram_bins["type"] == FeatureType.NUMERIC.value:
        nref = NumericReference.from_storage(ref.histogram_bins, ref.summary_stats)
        data = clean_numeric(values)
        cur = bin_counts(data, nref.edges) if data.size else [0] * len(nref.counts)
        cur_frac, ref_frac = _fractions(cur), _fractions(list(nref.counts))
        bins = [
            NumericBin(
                index=i,
                lower=nref.edges[i],
                upper=nref.edges[i + 1],
                reference_count=nref.counts[i],
                reference_fraction=ref_frac[i] or 0.0,
                current_count=cur[i],
                current_fraction=cur_frac[i],
            )
            for i in range(len(nref.counts))
        ]
        return DistributionResponse(
            **base,
            feature_type=FeatureType.NUMERIC,
            reference_size=nref.count,
            current_size=int(data.size),
            reference_missing_rate=nref.missing_rate,
            current_missing_rate=(len(values) - data.size) / len(values) if values else None,
            bins=bins,
            current_below_reference_range=int((data < nref.edges[0]).sum()),
            current_above_reference_range=int((data > nref.edges[-1]).sum()),
            reference_summary=dict(ref.summary_stats) | {"sample": None},
            current_summary=_numeric_current_summary(data),
        )

    cref = CategoricalReference.from_storage(ref.histogram_bins, ref.summary_stats)
    ref_counts = cref.counts_by_category
    cur_counts = categorical_counts(values)
    cur_total = sum(cur_counts.values())
    names = sorted(
        set(ref_counts) | set(cur_counts),
        key=lambda c: (-(ref_counts.get(c, 0) + cur_counts.get(c, 0)), c),
    )
    shown, rest = names[:max_categories], names[max_categories:]
    cats = [
        CategoryBin(
            category=c,
            reference_count=ref_counts.get(c, 0),
            reference_fraction=ref_counts.get(c, 0) / cref.count,
            current_count=cur_counts.get(c, 0),
            current_fraction=cur_counts.get(c, 0) / cur_total if cur_total else None,
            unseen_in_reference=c not in ref_counts,
        )
        for c in shown
    ]
    if rest:
        r_cnt = sum(ref_counts.get(c, 0) for c in rest)
        c_cnt = sum(cur_counts.get(c, 0) for c in rest)
        cats.append(
            CategoryBin(
                category=OTHER_CATEGORY,
                reference_count=r_cnt,
                reference_fraction=r_cnt / cref.count,
                current_count=c_cnt,
                current_fraction=c_cnt / cur_total if cur_total else None,
                unseen_in_reference=all(c not in ref_counts for c in rest),
            )
        )
    return DistributionResponse(
        **base,
        feature_type=FeatureType.CATEGORICAL,
        reference_size=cref.count,
        current_size=cur_total,
        reference_missing_rate=cref.missing_rate,
        current_missing_rate=cur_counts.get(MISSING_CATEGORY, 0) / cur_total if cur_total else None,
        categories=cats,
        reference_summary=dict(ref.summary_stats),
        current_summary={"count": cur_total, "n_categories": len(cur_counts)},
    )
