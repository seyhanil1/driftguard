import math
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)

from app.engine.drift import PREDICTION_FEATURE, DriftStatus, FeatureType

Scalar = str | int | float | bool | None
Label = str | int | float | bool

MAX_INGEST_BATCH = 1000
MAX_REFERENCE_VALUES = 100_000
FeatureName = Annotated[str, Field(min_length=1, max_length=128)]


def _reject_non_finite(value: object, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: NaN/Infinity is not allowed (use null for missing values)")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------------------ models


class FeatureSpec(StrictModel):
    name: FeatureName
    type: FeatureType


class ModelCreate(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=128)]
    version: Annotated[str, Field(min_length=1, max_length=64)]
    feature_schema: Annotated[list[FeatureSpec], Field(min_length=1, max_length=500)]
    reference_data: (
        dict[FeatureName, Annotated[list[Scalar], Field(max_length=MAX_REFERENCE_VALUES)]] | None
    ) = None
    webhook_url: HttpUrl | None = Field(
        default=None, description="POSTed to when a drift alert is raised"
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = [f.name for f in self.feature_schema]
        if len(set(names)) != len(names):
            raise ValueError("feature_schema contains duplicate feature names")
        if PREDICTION_FEATURE in names:
            raise ValueError(f"'{PREDICTION_FEATURE}' is reserved for the model output")
        if self.reference_data is not None:
            unknown = sorted(set(self.reference_data) - set(names) - {PREDICTION_FEATURE})
            if unknown:
                raise ValueError(f"reference_data has features not in feature_schema: {unknown}")
            for feat, vals in self.reference_data.items():
                for v in vals:
                    _reject_non_finite(v, f"reference_data[{feat}]")
        return self


class ReferenceUpload(StrictModel):
    data: dict[FeatureName, Annotated[list[Scalar], Field(max_length=MAX_REFERENCE_VALUES)]] = (
        Field(min_length=1)
    )

    @field_validator("data")
    @classmethod
    def _finite(cls, data: dict[str, list[Scalar]]) -> dict[str, list[Scalar]]:
        for feat, vals in data.items():
            for v in vals:
                _reject_non_finite(v, f"data[{feat}]")
        return data


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    version: str
    feature_schema: list[FeatureSpec]
    reference_features: list[str] = Field(default_factory=list)
    webhook_url: str | None = None
    created_at: datetime


class ModelCreated(ModelRead):
    api_key: str = Field(description="Shown once. Store it securely; only its hash is kept.")


# ----------------------------------------------------------------------------- ingest


class PredictionIn(StrictModel):
    features: dict[FeatureName, Scalar]
    prediction: Label
    actual_label: Label | None = None
    latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    timestamp: AwareDatetime | None = None

    @model_validator(mode="after")
    def _finite(self) -> Self:
        for k, v in self.features.items():
            _reject_non_finite(v, f"features[{k}]")
        _reject_non_finite(self.prediction, "prediction")
        _reject_non_finite(self.actual_label, "actual_label")
        return self


class IngestRequest(StrictModel):
    predictions: Annotated[list[PredictionIn], Field(min_length=1, max_length=MAX_INGEST_BATCH)]


class IngestResponse(BaseModel):
    model_id: uuid.UUID
    accepted: int


# ------------------------------------------------------------------------------- drift


class FeatureDriftRead(BaseModel):
    id: int | None = Field(default=None, description="null when persist=false")
    feature_name: str
    feature_type: FeatureType
    status: DriftStatus
    psi_score: float | None
    ks_stat: float | None
    ks_pvalue: float | None
    wasserstein_dist: float | None
    chi2_stat: float | None
    chi2_pvalue: float | None
    reference_size: int
    current_size: int
    missing_rate: float | None = None
    out_of_range_rate: float | None = None


class DriftResponse(BaseModel):
    model_id: uuid.UUID
    window_start: datetime
    window_end: datetime
    sample_count: int
    overall_status: DriftStatus
    reports: list[FeatureDriftRead]
    features_without_reference: list[str]


# ------------------------------------------------------------------------------ alerts

AlertState = Literal["open", "acknowledged", "resolved"]


class AlertRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: uuid.UUID
    feature_name: str
    severity: Literal["warning", "drift"]
    state: AlertState
    message: str
    details: dict[str, Any]
    window_end: datetime
    occurrences: int
    created_at: datetime
    last_seen_at: datetime
    acknowledged_at: datetime | None
    resolved_at: datetime | None
    webhook_status: Literal["disabled", "pending", "delivered", "failed"]
    webhook_attempts: int
    webhook_last_error: str | None
    webhook_delivered_at: datetime | None


# ---------------------------------------------------------------------------- dashboard


class LatestFeatureStatus(BaseModel):
    feature_name: str
    feature_type: FeatureType
    status: DriftStatus
    psi_score: float | None
    ks_pvalue: float | None
    chi2_pvalue: float | None
    wasserstein_dist: float | None
    missing_rate: float | None
    out_of_range_rate: float | None


class LatestDrift(BaseModel):
    status: DriftStatus
    window_start: datetime
    window_end: datetime
    evaluated_at: datetime
    features: list[LatestFeatureStatus]


class ActiveAlerts(BaseModel):
    total: int
    warning: int
    drift: int


class OverviewResponse(BaseModel):
    model_id: uuid.UUID
    name: str
    version: str
    window_hours: int
    total_predictions: int
    window_predictions: int
    first_prediction_at: datetime | None
    last_prediction_at: datetime | None
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    features_monitored: int
    latest_drift: LatestDrift | None
    drift_status: DriftStatus
    active_alerts: ActiveAlerts


class HistoryPoint(BaseModel):
    window_start: datetime
    window_end: datetime
    evaluated_at: datetime
    status: DriftStatus
    psi_score: float | None
    ks_stat: float | None
    ks_pvalue: float | None
    wasserstein_dist: float | None
    chi2_stat: float | None
    chi2_pvalue: float | None
    missing_rate: float | None
    out_of_range_rate: float | None
    current_size: int


class FeatureHistory(BaseModel):
    feature_name: str
    feature_type: FeatureType
    points: list[HistoryPoint]


class DriftHistoryResponse(BaseModel):
    model_id: uuid.UUID
    since: datetime
    series: list[FeatureHistory]


class NumericBin(BaseModel):
    index: int
    lower: float
    upper: float
    reference_count: int
    reference_fraction: float
    current_count: int
    current_fraction: float | None


class CategoryBin(BaseModel):
    category: str
    reference_count: int
    reference_fraction: float
    current_count: int
    current_fraction: float | None
    unseen_in_reference: bool


class DistributionResponse(BaseModel):
    model_id: uuid.UUID
    feature_name: str
    feature_type: FeatureType
    window_start: datetime
    window_end: datetime
    reference_size: int
    current_size: int
    reference_missing_rate: float
    current_missing_rate: float | None
    # Numeric: equal-frequency reference bins; the first/last bin also receive current
    # values outside the reference range (as PSI does) - those are counted separately too.
    bins: list[NumericBin] | None = None
    current_below_reference_range: int | None = None
    current_above_reference_range: int | None = None
    # Categorical: union of reference and current categories (top N, rest in "__other__").
    categories: list[CategoryBin] | None = None
    reference_summary: dict[str, Any]
    current_summary: dict[str, Any]
