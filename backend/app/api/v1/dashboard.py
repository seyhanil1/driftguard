from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.api.deps import AsOfDep, AuthorizedModelDep, CacheDep, SessionDep, SettingsDep
from app.db.types import utcnow
from app.schemas import DistributionResponse, DriftHistoryResponse, OverviewResponse
from app.services.dashboard import (
    FeatureNotMonitoredError,
    build_distribution,
    build_history,
    build_overview,
)

router = APIRouter(prefix="/v1/models/{model_id}", tags=["dashboard"])


@router.get("/overview")
async def overview(
    model: AuthorizedModelDep,
    session: SessionDep,
    cache: CacheDep,
    settings: SettingsDep,
    window_hours: Annotated[int, Query(ge=1, le=24 * 90)] = 24,
) -> OverviewResponse:
    """Headline numbers: traffic, latency (avg / p95 over the window), drift, open alerts."""
    return await build_overview(session, cache, settings, model, window_hours)


@router.get("/drift/history")
async def drift_history(
    model: AuthorizedModelDep,
    session: SessionDep,
    hours: Annotated[int, Query(ge=1, le=24 * 365, description="Look-back by window_end")] = 168,
    feature: Annotated[str | None, Query(max_length=128)] = None,
    limit_per_feature: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> DriftHistoryResponse:
    """Per-feature time series of persisted drift evaluations (oldest -> newest)."""
    return await build_history(
        session, model, hours=hours, feature=feature, limit_per_feature=limit_per_feature
    )


@router.get("/features/{feature_name}/distribution")
async def feature_distribution(
    feature_name: str,
    model: AuthorizedModelDep,
    session: SessionDep,
    as_of: AsOfDep,
    window_hours: Annotated[int, Query(ge=1, le=24 * 90)] = 24,
    max_samples: Annotated[int, Query(ge=1, le=100_000)] = 10_000,
    max_categories: Annotated[int, Query(ge=1, le=500)] = 50,
) -> DistributionResponse:
    """Reference vs. current histogram (numeric bins or category shares) for one feature.

    ``__prediction__`` selects the model output.
    """
    window_end = as_of or utcnow()
    try:
        return await build_distribution(
            session,
            model,
            feature_name,
            window_start=window_end - timedelta(hours=window_hours),
            window_end=window_end,
            max_samples=max_samples,
            max_categories=max_categories,
        )
    except FeatureNotMonitoredError as exc:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"feature '{feature_name}' has no reference distribution"
        ) from exc
