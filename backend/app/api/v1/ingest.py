from fastapi import APIRouter, HTTPException, status

from app.api.deps import IngestModelDep, SessionDep
from app.db.models import PredictionLog
from app.db.types import utcnow
from app.schemas import IngestRequest, IngestResponse
from app.services.ingest import validate_batch
from app.services.references import schema_types

router = APIRouter(prefix="/v1", tags=["ingest"])


@router.post("/ingest", status_code=status.HTTP_201_CREATED)
async def ingest(
    payload: IngestRequest, model: IngestModelDep, session: SessionDep
) -> IngestResponse:
    """Store a batch of predictions for the model identified by ``X-API-Key``.

    The batch is atomic: if any record is invalid nothing is stored.
    """
    errors = validate_batch(schema_types(model.feature_schema), payload.predictions)
    if errors:
        raise HTTPException(422, detail=errors)

    now = utcnow()
    session.add_all(
        PredictionLog(
            model_id=model.id,
            features_json=p.features,
            prediction=p.prediction,
            actual_label=p.actual_label,
            latency_ms=p.latency_ms,
            timestamp=p.timestamp or now,
        )
        for p in payload.predictions
    )
    await session.commit()
    return IngestResponse(model_id=model.id, accepted=len(payload.predictions))
