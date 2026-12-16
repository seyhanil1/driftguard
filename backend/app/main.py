import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health
from app.api.v1 import alerts, dashboard, ingest, models
from app.cache import build_cache
from app.config import Settings, get_settings
from app.db.session import build_engine, build_sessionmaker, create_all
from app.services.scheduler import evaluation_loop

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = build_engine(settings.database_url)
        cache = build_cache(settings.redis_url)
        webhook_http = httpx.AsyncClient(timeout=settings.webhook_timeout_seconds)
        app.state.engine = engine
        app.state.sessionmaker = build_sessionmaker(engine)
        app.state.cache = cache
        app.state.webhook_http = webhook_http
        if settings.db_auto_create:
            await create_all(engine)
        log.info(
            "database=%s cache=%s", engine.url.render_as_string(hide_password=True), cache.backend
        )
        scheduler: asyncio.Task[None] | None = None
        if settings.drift_eval_interval_seconds > 0:
            scheduler = asyncio.create_task(
                evaluation_loop(app, settings.drift_eval_interval_seconds), name="drift-scheduler"
            )
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await scheduler
            await webhook_http.aclose()
            await app.state.cache.aclose()
            await engine.dispose()

    app = FastAPI(
        title="DriftGuard",
        version="0.2.0",
        description="ML observability & drift monitoring API",
        lifespan=lifespan,
    )
    app.state.settings = settings
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,  # auth is by header keys, never cookies
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "X-Admin-Key"],
            max_age=600,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the offending ``input`` back, which crashes
        # with a 500 when it is NaN/Infinity (not JSON-serialisable) and needlessly
        # reflects large payloads. Return only location / message / type.
        detail = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(detail)})

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(dashboard.router)
    app.include_router(alerts.router)
    app.include_router(ingest.router)
    return app


app = create_app()
