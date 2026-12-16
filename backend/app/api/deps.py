import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache import Cache
from app.config import Settings
from app.db.models import MLModel
from app.security import constant_time_equals, hash_api_key


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        yield session


def get_cache(request: Request) -> Cache:
    cache: Cache = request.app.state.cache
    return cache


SettingsDep = Annotated[Settings, Depends(get_settings)]
CacheDep = Annotated[Cache, Depends(get_cache)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="missing or invalid credentials",
    headers={"WWW-Authenticate": "ApiKey"},
)


def _is_admin(settings: Settings, provided: str | None) -> bool:
    return provided is not None and constant_time_equals(
        provided, settings.admin_api_key.get_secret_value()
    )


async def require_admin(
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header()] = None,
) -> None:
    if not _is_admin(settings, x_admin_key):
        raise _UNAUTHORIZED


async def model_from_api_key(
    session: SessionDep,
    x_api_key: Annotated[str | None, Header()] = None,
) -> MLModel:
    """Authenticate an SDK/ingest caller: the model is identified by its API key."""
    if not x_api_key:
        raise _UNAUTHORIZED
    model = await session.scalar(select(MLModel).where(MLModel.api_key == hash_api_key(x_api_key)))
    if model is None:
        raise _UNAUTHORIZED
    return model


async def authorized_model(
    model_id: uuid.UUID,
    session: SessionDep,
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> MLModel:
    """Per-model access: the admin key (any model) or that model's own API key.

    Authentication happens before the lookup, so unauthenticated callers cannot probe
    which model ids exist (always 401, never 404).
    """
    if _is_admin(settings, x_admin_key):
        found: MLModel | None = await session.get(MLModel, model_id)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "model not found")
        return found
    if x_api_key:
        owned: MLModel | None = await session.scalar(
            select(MLModel).where(
                MLModel.id == model_id, MLModel.api_key == hash_api_key(x_api_key)
            )
        )
        if owned is not None:
            return owned
    raise _UNAUTHORIZED


AdminDep = Depends(require_admin)
IngestModelDep = Annotated[MLModel, Depends(model_from_api_key)]
AuthorizedModelDep = Annotated[MLModel, Depends(authorized_model)]


def resolve_as_of(
    as_of: Annotated[
        datetime | None,
        Query(description="Evaluate as of this instant (ISO 8601; naive = UTC). Default: now."),
    ] = None,
) -> datetime | None:
    if as_of is None:
        return None
    as_of = as_of.replace(tzinfo=UTC) if as_of.tzinfo is None else as_of.astimezone(UTC)
    if as_of > datetime.now(UTC) + timedelta(minutes=1):
        raise HTTPException(422, "as_of is in the future")
    return as_of


AsOfDep = Annotated[datetime | None, Depends(resolve_as_of)]
