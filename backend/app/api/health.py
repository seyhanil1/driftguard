import logging
from typing import Any

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

router = APIRouter(prefix="/health", tags=["health"])
log = logging.getLogger(__name__)


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict[str, Any]:
    """DB must be up. Redis is checked only if configured; otherwise the in-memory
    fallback is reported as ``"disabled"`` and counts as healthy."""
    checks: dict[str, str] = {}
    try:
        async with request.app.state.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:
        log.exception("readiness: database check failed")
        checks["database"] = "unavailable"

    cache = request.app.state.cache
    if cache.backend == "redis":
        try:
            await cache.ping()
            checks["redis"] = "ok"
        except Exception:
            log.exception("readiness: redis check failed")
            checks["redis"] = "unavailable"
    else:
        checks["redis"] = "disabled"

    healthy = all(v in ("ok", "disabled") for v in checks.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if healthy else "degraded", "checks": checks}
