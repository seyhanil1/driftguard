from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.engine.drift import DriftThresholds

DEV_ADMIN_KEY = "dev-admin-key"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Local default needs no Docker: SQLite file + in-memory cache. docker-compose overrides
    # both with PostgreSQL / Redis.
    database_url: str = "sqlite+aiosqlite:///./driftguard.db"
    redis_url: str | None = None  # unset/empty -> in-memory cache fallback
    db_auto_create: bool = True  # create_all on startup (Alembic arrives in a later phase)

    admin_api_key: SecretStr = SecretStr(DEV_ADMIN_KEY)

    # --- CORS (browser clients such as the Next.js dashboard) -------------------------
    # Comma-separated origins. The dashboard talks to the API through its own server-side
    # proxy, so this is only needed for browsers calling the API directly (e.g. Swagger on
    # another origin, custom UIs). Credentials/cookies are never allowed cross-origin.
    cors_allow_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # --- drift thresholds -------------------------------------------------------------
    psi_warning_threshold: float = Field(default=0.1, ge=0)
    psi_drift_threshold: float = Field(default=0.25, ge=0)
    significance_level: float = Field(default=0.01, gt=0, lt=1)
    min_current_samples: int = Field(default=30, ge=1)
    min_reference_samples: int = Field(default=30, ge=2)
    quality_rate_warning: float = Field(default=0.05, ge=0, le=1)
    quality_rate_drift: float = Field(default=0.20, ge=0, le=1)
    reference_bins: int = Field(default=10, ge=2, le=100)
    max_categories: int = Field(default=200, ge=2)

    # --- background evaluation + caching ----------------------------------------------
    drift_eval_interval_seconds: int = Field(default=0, ge=0, description="0 disables")
    drift_eval_window_hours: int = Field(default=24, ge=1, le=24 * 90)
    overview_cache_ttl_seconds: int = Field(default=5, ge=0, description="0 disables")

    # --- alert webhooks ---------------------------------------------------------------
    alert_webhook_url: str | None = None  # fallback for models without their own webhook_url
    webhook_signing_secret: SecretStr | None = None  # HMAC-SHA256 of the body if set
    webhook_timeout_seconds: float = Field(default=5.0, gt=0)
    webhook_max_attempts: int = Field(default=3, ge=1, le=10)
    webhook_backoff_seconds: float = Field(default=0.5, ge=0)
    # None -> allowed except in production (SSRF guard; local demos post to localhost).
    webhook_allow_private_hosts: bool | None = None

    @field_validator("redis_url", "alert_webhook_url", "webhook_signing_secret", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.psi_warning_threshold > self.psi_drift_threshold:
            raise ValueError("psi_warning_threshold must be <= psi_drift_threshold")
        if self.quality_rate_warning > self.quality_rate_drift:
            raise ValueError("quality_rate_warning must be <= quality_rate_drift")
        if "*" in self.cors_origins and self.environment == "production":
            raise ValueError("CORS_ALLOW_ORIGINS must list explicit origins in production")
        if self.environment == "production":
            key = self.admin_api_key.get_secret_value()
            if key == DEV_ADMIN_KEY or len(key) < 16:
                raise ValueError("production requires a non-default ADMIN_API_KEY (>= 16 chars)")
            if self.database_url.startswith("sqlite"):
                raise ValueError("production requires a server database (set DATABASE_URL)")
        return self

    @property
    def thresholds(self) -> DriftThresholds:
        return DriftThresholds(
            psi_warning=self.psi_warning_threshold,
            psi_drift=self.psi_drift_threshold,
            alpha=self.significance_level,
            min_samples=self.min_current_samples,
            quality_warning=self.quality_rate_warning,
            quality_drift=self.quality_rate_drift,
        )

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def allow_private_webhooks(self) -> bool:
        if self.webhook_allow_private_hosts is not None:
            return self.webhook_allow_private_hosts
        return self.environment != "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
