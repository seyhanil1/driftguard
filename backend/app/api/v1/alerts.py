from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, status
from sqlalchemy import select

from app.api.deps import AuthorizedModelDep, SessionDep, SettingsDep, _is_admin
from app.db.models import Alert, MLModel
from app.db.types import utcnow
from app.schemas import AlertRead, AlertState
from app.security import hash_api_key

router = APIRouter(prefix="/v1", tags=["alerts"])

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="missing or invalid credentials",
    headers={"WWW-Authenticate": "ApiKey"},
)


@router.get("/models/{model_id}/alerts")
async def list_alerts(
    model: AuthorizedModelDep,
    session: SessionDep,
    state: Annotated[AlertState | None, Query(description="Filter; default: all")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AlertRead]:
    stmt = select(Alert).where(Alert.model_id == model.id)
    if state == "open":
        stmt = stmt.where(Alert.acknowledged_at.is_(None), Alert.resolved_at.is_(None))
    elif state == "acknowledged":
        stmt = stmt.where(Alert.acknowledged_at.is_not(None), Alert.resolved_at.is_(None))
    elif state == "resolved":
        stmt = stmt.where(Alert.resolved_at.is_not(None))
    rows = await session.scalars(
        stmt.order_by(Alert.created_at.desc(), Alert.id.desc()).limit(limit).offset(offset)
    )
    return [AlertRead.model_validate(a) for a in rows.all()]


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: int,
    session: SessionDep,
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> AlertRead:
    """Mark an alert as seen (idempotent). Admin key, or the owning model's API key."""
    admin = _is_admin(settings, x_admin_key)
    if not admin and not x_api_key:
        raise _UNAUTHORIZED
    alert = await session.get(Alert, alert_id)
    if admin:
        if alert is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "alert not found")
    else:
        owner = await session.get(MLModel, alert.model_id) if alert is not None else None
        # Same response for "no such alert" and "someone else's alert".
        if alert is None or owner is None or owner.api_key != hash_api_key(x_api_key or ""):
            raise _UNAUTHORIZED
    if alert.acknowledged_at is None:
        alert.acknowledged_at = utcnow()
        await session.commit()
    return AlertRead.model_validate(alert)
