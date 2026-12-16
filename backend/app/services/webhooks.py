"""Alert webhook delivery: signed JSON POST with retries; never raises into callers."""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import socket
from collections.abc import Sequence
from urllib.parse import urlsplit

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import Alert, MLModel
from app.db.types import utcnow
from app.schemas import AlertRead

log = logging.getLogger(__name__)


class BlockedTargetError(Exception):
    pass


def _is_private(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def check_target(url: str, *, allow_private: bool) -> None:
    """Reject non-http(s) URLs and (unless allowed) hosts resolving to internal addresses.

    Best-effort SSRF guard: the check resolves DNS separately from the request, so it does
    not defend against DNS rebinding. Webhook URLs are only settable by admins.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BlockedTargetError("webhook URL must be http(s) with a host")
    if allow_private:
        return
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            parts.hostname,
            parts.port or (443 if parts.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise BlockedTargetError(f"cannot resolve {parts.hostname}") from exc
    for info in infos:
        if _is_private(ipaddress.ip_address(info[4][0])):
            raise BlockedTargetError(f"{parts.hostname} resolves to a non-public address")


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def _deliver_one(
    http: httpx.AsyncClient, settings: Settings, session: AsyncSession, alert: Alert
) -> None:
    model = await session.get(MLModel, alert.model_id)
    url = (model.webhook_url if model else None) or settings.alert_webhook_url
    if model is None or not url:
        alert.webhook_status = "disabled"
        return
    payload = {
        "event": "drift.alert",
        "model": {"id": str(model.id), "name": model.name, "version": model.version},
        "alert": AlertRead.model_validate(alert).model_dump(mode="json"),
    }
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "driftguard-webhook/0.2",
        "X-DriftGuard-Event": "drift.alert",
        "X-DriftGuard-Delivery": str(alert.id),
    }
    if settings.webhook_signing_secret is not None:
        headers["X-DriftGuard-Signature"] = sign(
            settings.webhook_signing_secret.get_secret_value(), body
        )

    error: str | None = None
    for attempt in range(1, settings.webhook_max_attempts + 1):
        alert.webhook_attempts = attempt
        try:
            await check_target(url, allow_private=settings.allow_private_webhooks)
            resp = await http.post(url, content=body, headers=headers)
            if 200 <= resp.status_code < 300:
                alert.webhook_status = "delivered"
                alert.webhook_delivered_at = utcnow()
                alert.webhook_last_error = None
                return
            error = f"HTTP {resp.status_code}"
        except BlockedTargetError as exc:
            error = str(exc)
            break  # retrying will not help
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
        if attempt < settings.webhook_max_attempts:
            await asyncio.sleep(settings.webhook_backoff_seconds * 2 ** (attempt - 1))
    alert.webhook_status = "failed"
    alert.webhook_last_error = (error or "unknown error")[:500]


async def deliver_alert_webhooks(
    sessionmaker: async_sessionmaker[AsyncSession],
    http: httpx.AsyncClient,
    settings: Settings,
    alert_ids: Sequence[int],
) -> None:
    for alert_id in alert_ids:
        try:
            async with sessionmaker() as session:
                alert = await session.get(Alert, alert_id)
                if alert is None or alert.webhook_status != "pending":
                    continue
                await _deliver_one(http, settings, session, alert)
                await session.commit()
        except Exception:
            log.exception("webhook delivery for alert %s crashed", alert_id)
