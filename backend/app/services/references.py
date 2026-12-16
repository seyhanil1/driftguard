from collections.abc import Mapping, Sequence
from typing import Any

from app.config import Settings
from app.engine.drift import (
    PREDICTION_FEATURE,
    CategoricalReference,
    FeatureType,
    NumericReference,
    build_categorical_reference,
    build_numeric_reference,
    categorical_counts,
    clean_numeric,
)


class InvalidReferenceError(ValueError):
    """Reference data cannot be turned into a usable distribution (maps to HTTP 422)."""


def schema_types(feature_schema: Sequence[Mapping[str, Any]]) -> dict[str, FeatureType]:
    return {str(f["name"]): FeatureType(f["type"]) for f in feature_schema}


def value_matches_type(ftype: FeatureType, value: object) -> bool:
    """``None`` is always allowed (missing). Numeric accepts int/float but not bool/str."""
    if value is None:
        return True
    if ftype is FeatureType.NUMERIC:
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, str | int | float | bool)


def infer_type(values: Sequence[object]) -> FeatureType:
    """Numeric if every non-null value is a (non-bool) number, else categorical."""
    present = [v for v in values if v is not None]
    if present and all(value_matches_type(FeatureType.NUMERIC, v) for v in present):
        return FeatureType.NUMERIC
    return FeatureType.CATEGORICAL


def build_reference_rows(
    types: Mapping[str, FeatureType],
    data: Mapping[str, Sequence[object]],
    settings: Settings,
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """Return ``{feature: (histogram_bins, summary_stats)}`` ready for persistence."""
    rows: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for feature, values in data.items():
        ftype = types.get(feature)
        if ftype is None and feature == PREDICTION_FEATURE:
            ftype = infer_type(values)  # the model output has no declared schema entry
        if ftype is None:
            raise InvalidReferenceError(f"feature '{feature}' is not in the model's feature_schema")
        bad = next((v for v in values if not value_matches_type(ftype, v)), None)
        if bad is not None:
            raise InvalidReferenceError(
                f"feature '{feature}' is {ftype.value} but got value {bad!r}"
            )
        if ftype is FeatureType.NUMERIC:
            usable = int(clean_numeric(values).size)
        else:
            usable = sum(categorical_counts(values).values())
        if usable < settings.min_reference_samples:
            raise InvalidReferenceError(
                f"feature '{feature}' has {usable} usable reference values; "
                f"at least {settings.min_reference_samples} required"
            )
        ref: NumericReference | CategoricalReference
        if ftype is FeatureType.NUMERIC:
            ref = build_numeric_reference(values, n_bins=settings.reference_bins)
        else:
            ref = build_categorical_reference(values)
            if len(ref.categories) > settings.max_categories:
                raise InvalidReferenceError(
                    f"feature '{feature}' has {len(ref.categories)} categories; "
                    f"max is {settings.max_categories}"
                )
        rows[feature] = ref.to_storage()
    return rows
