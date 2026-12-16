import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.api.deps import AdminDep, AsOfDep, AuthorizedModelDep, SessionDep, SettingsDep
from app.db.models import MLModel, ReferenceDistribution
from app.schemas import (
    DriftResponse,
    ModelCreate,
    ModelCreated,
    ModelRead,
    ReferenceUpload,
)
from app.security import generate_api_key, hash_api_key
from app.services.drift import NoReferenceError, compute_drift
from app.services.references import InvalidReferenceError, build_reference_rows, schema_types
from app.services.webhooks import deliver_alert_webhooks

router = APIRouter(prefix="/v1/models", tags=["models"])


async def _reference_features(
    session: SessionDep, model_ids: Sequence[uuid.UUID]
) -> Mapping[uuid.UUID, list[str]]:
    result: dict[uuid.UUID, list[str]] = defaultdict(list)
    if model_ids:
        rows = await session.execute(
            select(ReferenceDistribution.model_id, ReferenceDistribution.feature_name)
            .where(ReferenceDistribution.model_id.in_(model_ids))
            .order_by(ReferenceDistribution.feature_name)
        )
        for model_id, feature in rows:
            result[model_id].append(feature)
    return result


def _to_read(model: MLModel, reference_features: list[str]) -> ModelRead:
    read = ModelRead.model_validate(model)
    read.reference_features = reference_features
    return read


def _store_references(
    session: SessionDep,
    model_id: uuid.UUID,
    rows: Mapping[str, tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    session.add_all(
        ReferenceDistribution(
            model_id=model_id, feature_name=name, histogram_bins=hist, summary_stats=summ
        )
        for name, (hist, summ) in rows.items()
    )


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=[AdminDep])
async def create_model(
    payload: ModelCreate, session: SessionDep, settings: SettingsDep
) -> ModelCreated:
    """Register a model. The raw ``api_key`` is returned once and never stored."""
    types = {f.name: f.type for f in payload.feature_schema}
    try:
        reference_rows = (
            build_reference_rows(types, payload.reference_data, settings)
            if payload.reference_data
            else {}
        )
    except InvalidReferenceError as exc:
        raise HTTPException(422, str(exc)) from exc

    api_key = generate_api_key()
    model = MLModel(
        name=payload.name,
        version=payload.version,
        api_key=hash_api_key(api_key),
        feature_schema=[f.model_dump(mode="json") for f in payload.feature_schema],
        webhook_url=str(payload.webhook_url) if payload.webhook_url else None,
    )
    session.add(model)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"model '{payload.name}' version '{payload.version}' exists"
        ) from exc
    _store_references(session, model.id, reference_rows)
    await session.commit()

    base = _to_read(model, sorted(reference_rows))
    return ModelCreated(**base.model_dump(), api_key=api_key)


@router.get("", dependencies=[AdminDep])
async def list_models(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ModelRead]:
    models = (
        await session.scalars(
            select(MLModel)
            .order_by(MLModel.created_at.desc(), MLModel.id)
            .limit(limit)
            .offset(offset)
        )
    ).all()
    refs = await _reference_features(session, [m.id for m in models])
    return [_to_read(m, refs.get(m.id, [])) for m in models]


@router.get("/{model_id}")
async def get_model(model: AuthorizedModelDep, session: SessionDep) -> ModelRead:
    refs = await _reference_features(session, [model.id])
    return _to_read(model, refs.get(model.id, []))


@router.post("/{model_id}/reference")
async def upload_reference(
    payload: ReferenceUpload, model: AuthorizedModelDep, session: SessionDep, settings: SettingsDep
) -> ModelRead:
    """(Re)define reference distributions. Features in ``data`` are replaced; others kept."""
    try:
        rows = build_reference_rows(schema_types(model.feature_schema), payload.data, settings)
    except InvalidReferenceError as exc:
        raise HTTPException(422, str(exc)) from exc
    await session.execute(
        delete(ReferenceDistribution).where(
            ReferenceDistribution.model_id == model.id,
            ReferenceDistribution.feature_name.in_(list(rows)),
        )
    )
    _store_references(session, model.id, rows)
    await session.commit()
    refs = await _reference_features(session, [model.id])
    return _to_read(model, refs.get(model.id, []))


@router.get("/{model_id}/drift")
async def get_drift(
    request: Request,
    background: BackgroundTasks,
    model: AuthorizedModelDep,
    session: SessionDep,
    settings: SettingsDep,
    as_of: AsOfDep,
    window_hours: Annotated[int, Query(ge=1, le=24 * 90, description="Look-back window")] = 24,
    max_samples: Annotated[int, Query(ge=1, le=100_000, description="Newest N rows used")] = 10_000,
    persist: Annotated[bool, Query(description="Store results and update alerts")] = True,
) -> DriftResponse:
    """Compute drift of the window ``(as_of - window_hours, as_of]`` vs. the reference.

    ``as_of`` defaults to now (and may not be in the future); a past value re-evaluates
    historical traffic. With ``persist`` the snapshot is stored for ``drift/history`` and
    alerts are raised/updated (webhooks fire after the response).
    """
    try:
        outcome = await compute_drift(
            session,
            model,
            settings,
            window_hours=window_hours,
            max_samples=max_samples,
            persist=persist,
            as_of=as_of,
        )
    except NoReferenceError as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "model has no reference distribution; POST /v1/models/{id}/reference first",
        ) from exc
    if outcome.new_alert_ids:
        background.add_task(
            deliver_alert_webhooks,
            request.app.state.sessionmaker,
            request.app.state.webhook_http,
            settings,
            outcome.new_alert_ids,
        )
    return outcome.response
