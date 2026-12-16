"""Periodic drift evaluation of every model that has a reference distribution.

Single-instance by design (no distributed lock): run one API replica with the scheduler
enabled, or trigger ``GET /v1/models/{id}/drift`` from an external cron.
"""

import asyncio
import logging

from fastapi import FastAPI
from sqlalchemy import select

from app.db.models import MLModel, ReferenceDistribution
from app.services.drift import NoReferenceError, compute_drift
from app.services.webhooks import deliver_alert_webhooks

log = logging.getLogger(__name__)


async def run_evaluation_cycle(app: FastAPI) -> int:
    """Evaluate all monitored models once; returns how many were evaluated."""
    settings = app.state.settings
    sessionmaker = app.state.sessionmaker
    async with sessionmaker() as session:
        ids = (
            await session.scalars(
                select(MLModel.id)
                .where(MLModel.id.in_(select(ReferenceDistribution.model_id)))
                .order_by(MLModel.created_at)
            )
        ).all()
    evaluated = 0
    for model_id in ids:
        try:
            async with sessionmaker() as session:
                model = await session.get(MLModel, model_id)
                if model is None:
                    continue
                outcome = await compute_drift(
                    session,
                    model,
                    settings,
                    window_hours=settings.drift_eval_window_hours,
                    max_samples=10_000,
                    persist=True,
                )
            evaluated += 1
            if outcome.new_alert_ids:
                await deliver_alert_webhooks(
                    sessionmaker, app.state.webhook_http, settings, outcome.new_alert_ids
                )
        except NoReferenceError:
            continue
        except Exception:
            log.exception("scheduled drift evaluation failed for model %s", model_id)
    return evaluated


async def evaluation_loop(app: FastAPI, interval_seconds: int) -> None:
    log.info("drift scheduler started (every %ss)", interval_seconds)
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await run_evaluation_cycle(app)
        except Exception:
            log.exception("drift evaluation cycle crashed")
