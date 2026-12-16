from datetime import datetime
from typing import Any

from httpx import AsyncClient

from tests.conftest import key


async def ingest_rows(
    client: AsyncClient,
    model: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    timestamp: datetime | None = None,
    predictions: list[float] | None = None,
    latencies: list[float] | None = None,
) -> None:
    """POST ``rows`` (feature dicts) in chunks; every row gets the same ``timestamp``."""
    for start in range(0, len(rows), 500):
        chunk = rows[start : start + 500]
        records = []
        for i, features in enumerate(chunk, start=start):
            rec: dict[str, Any] = {
                "features": features,
                "prediction": predictions[i] if predictions else 0.5,
            }
            if latencies:
                rec["latency_ms"] = latencies[i]
            if timestamp:
                rec["timestamp"] = timestamp.isoformat()
            records.append(rec)
        resp = await client.post("/v1/ingest", json={"predictions": records}, headers=key(model))
        assert resp.status_code == 201, resp.text
