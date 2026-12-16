"""Administrative helper: register models (needs the admin key, not a model key)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from ._convert import columns_to_json
from .client import MAX_REFERENCE_ROWS, PREDICTION_FEATURE, DriftGuardClient
from .errors import DriftGuardAPIError, DriftGuardConnectionError

__all__ = ["DriftGuardAdmin", "RegisteredModel"]


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    id: str
    name: str
    version: str
    api_key: str  # shown by the server once - keep it
    api_url: str
    reference_features: tuple[str, ...]

    def client(self, **kwargs: Any) -> DriftGuardClient:
        """A ready-to-use :class:`DriftGuardClient` for this model."""
        return DriftGuardClient(self.api_url, self.api_key, model_id=self.id, **kwargs)


class DriftGuardAdmin:
    def __init__(
        self,
        api_url: str,
        admin_key: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._http = httpx.Client(
            base_url=self._api_url,
            headers={"X-Admin-Key": admin_key, "User-Agent": "driftguard-python/0.2.0"},
            timeout=timeout,
            transport=transport,
        )

    def register_model(
        self,
        name: str,
        version: str,
        feature_schema: Mapping[str, str] | Sequence[Mapping[str, str]],
        *,
        reference: Any = None,
        predictions: Sequence[Any] | None = None,
        webhook_url: str | None = None,
    ) -> RegisteredModel:
        """Create a model.

        ``feature_schema`` is ``{"income": "numeric", "job": "categorical"}`` (or the API's
        list-of-dicts form). ``reference`` (DataFrame / columns / rows) and ``predictions``
        optionally upload the reference distributions in the same call.
        """
        if isinstance(feature_schema, Mapping):
            schema = [{"name": k, "type": v} for k, v in feature_schema.items()]
        else:
            schema = [dict(f) for f in feature_schema]
        body: dict[str, Any] = {"name": name, "version": version, "feature_schema": schema}
        if webhook_url:
            body["webhook_url"] = webhook_url
        if reference is not None or predictions is not None:
            columns = columns_to_json(reference) if reference is not None else {}
            if predictions is not None:
                columns[PREDICTION_FEATURE] = columns_to_json(
                    {PREDICTION_FEATURE: list(predictions)}
                )[PREDICTION_FEATURE]
            if any(len(v) > MAX_REFERENCE_ROWS for v in columns.values()):
                raise ValueError(f"reference is limited to {MAX_REFERENCE_ROWS} rows")
            body["reference_data"] = columns
        data = self._request("POST", "/v1/models", json=body)
        return RegisteredModel(
            id=data["id"],
            name=data["name"],
            version=data["version"],
            api_key=data["api_key"],
            api_url=self._api_url,
            reference_features=tuple(data.get("reference_features", ())),
        )

    def list_models(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("GET", "/v1/models")
        return result

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise DriftGuardConnectionError(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code >= 400:
            try:
                detail: Any = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text[:300]
            raise DriftGuardAPIError(resp.status_code, detail)
        return resp.json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "DriftGuardAdmin":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
