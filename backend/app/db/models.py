import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.db.types import JSONType, UTCDateTime, utcnow

# BIGINT identity on PostgreSQL, INTEGER rowid alias on SQLite (needed for autoincrement).
BigIntPK = BigInteger().with_variant(Integer, "sqlite")


class Base(DeclarativeBase):
    pass


class MLModel(Base):
    """A monitored model version. ``api_key`` stores the SHA-256 digest, never the raw key."""

    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_models_name_version"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128))
    version: Mapped[str] = mapped_column(String(64))
    api_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    feature_schema: Mapped[list[dict[str, Any]]] = mapped_column(JSONType)
    webhook_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class ReferenceDistribution(Base):
    __tablename__ = "reference_distributions"

    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("models.id", ondelete="CASCADE"), primary_key=True
    )
    feature_name: Mapped[str] = mapped_column(String(128), primary_key=True)
    histogram_bins: Mapped[dict[str, Any]] = mapped_column(JSONType)
    summary_stats: Mapped[dict[str, Any]] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    __table_args__ = (Index("ix_prediction_logs_model_ts", "model_id", "timestamp"),)

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    model_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("models.id", ondelete="CASCADE"))
    features_json: Mapped[dict[str, Any]] = mapped_column(JSONType)
    prediction: Mapped[Any] = mapped_column(JSONType)
    actual_label: Mapped[Any | None] = mapped_column(JSONType, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class DriftReport(Base):
    __tablename__ = "drift_reports"
    __table_args__ = (
        Index("ix_drift_reports_model_created", "model_id", "created_at"),
        Index("ix_drift_reports_model_window_end", "model_id", "window_end"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    model_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("models.id", ondelete="CASCADE"))
    feature_name: Mapped[str] = mapped_column(String(128))
    feature_type: Mapped[str] = mapped_column(String(16))
    psi_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ks_stat: Mapped[float | None] = mapped_column(Float, nullable=True)
    ks_pvalue: Mapped[float | None] = mapped_column(Float, nullable=True)
    wasserstein_dist: Mapped[float | None] = mapped_column(Float, nullable=True)
    chi2_stat: Mapped[float | None] = mapped_column(Float, nullable=True)
    chi2_pvalue: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24))
    reference_size: Mapped[int] = mapped_column(Integer)
    current_size: Mapped[int] = mapped_column(Integer)
    missing_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    out_of_range_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_start: Mapped[datetime] = mapped_column(UTCDateTime)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Alert(Base):
    """Raised when a feature's drift status is WARNING/DRIFT.

    One open alert per (model, feature): repeated evaluations bump ``occurrences`` /
    ``last_seen_at``; an escalation (warning -> drift) opens a new alert; a later OK
    evaluation sets ``resolved_at``. ``acknowledged_at`` is set by a human.
    """

    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_model_created", "model_id", "created_at"),
        Index("ix_alerts_model_feature", "model_id", "feature_name"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    model_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("models.id", ondelete="CASCADE"))
    drift_report_id: Mapped[int | None] = mapped_column(
        BigIntPK, ForeignKey("drift_reports.id", ondelete="SET NULL"), nullable=True
    )
    feature_name: Mapped[str] = mapped_column(String(128))
    severity: Mapped[str] = mapped_column(String(16))  # "warning" | "drift"
    message: Mapped[str] = mapped_column(String(512))
    details: Mapped[dict[str, Any]] = mapped_column(JSONType)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime)
    occurrences: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    acknowledged_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    # "disabled" (no webhook configured) | "pending" | "delivered" | "failed"
    webhook_status: Mapped[str] = mapped_column(String(16), default="disabled")
    webhook_attempts: Mapped[int] = mapped_column(Integer, default=0)
    webhook_last_error: Mapped[str | None] = mapped_column(String(512), nullable=True)
    webhook_delivered_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    @property
    def state(self) -> str:
        if self.resolved_at is not None:
            return "resolved"
        return "acknowledged" if self.acknowledged_at is not None else "open"
