from collections.abc import Mapping, Sequence
from typing import Any

from app.engine.drift import FeatureType
from app.schemas import PredictionIn
from app.services.references import value_matches_type

MAX_REPORTED_ERRORS = 20


def validate_batch(
    types: Mapping[str, FeatureType], predictions: Sequence[PredictionIn]
) -> list[dict[str, Any]]:
    """Check every record against the model's feature schema.

    Unknown features are rejected (they would silently never be monitored); missing
    features are allowed and treated as null. Returns at most ``MAX_REPORTED_ERRORS``.
    """
    errors: list[dict[str, Any]] = []
    for i, pred in enumerate(predictions):
        for name, value in pred.features.items():
            ftype = types.get(name)
            if ftype is None:
                errors.append({"index": i, "feature": name, "error": "unknown feature"})
            elif not value_matches_type(ftype, value):
                errors.append(
                    {"index": i, "feature": name, "error": f"expected {ftype.value}, got {value!r}"}
                )
            if len(errors) >= MAX_REPORTED_ERRORS:
                return errors
    return errors
