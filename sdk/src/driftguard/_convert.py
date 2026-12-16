"""Turn arbitrary Python / NumPy / pandas values into JSON-safe scalars.

Everything here is duck-typed so that NumPy and pandas stay optional dependencies.
"""

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

Scalar = str | int | float | bool | None


class _Unsupported:
    """Sentinel for values that have no sensible scalar form (arrays, dicts, ...)."""


UNSUPPORTED = _Unsupported()


def to_scalar(value: Any) -> Scalar | _Unsupported:
    """Best-effort conversion to ``str | int | float | bool | None``.

    * NaN / +-inf / pandas NA / NaT  -> ``None`` (the server treats null as "missing")
    * NumPy scalars, 0-d / 1-element arrays -> their Python value
    * Decimal -> float; Enum -> its value; datetime/date -> ISO string; bytes -> text
    * containers with more than one element -> ``UNSUPPORTED``
    """
    if value is None or isinstance(value, bool | str):
        return value
    if type(value).__name__ in ("NAType", "NaTType"):  # pandas.NA / pandas.NaT (NaT is a
        return None  # datetime subclass, so this must precede the datetime branch)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, Enum):
        return to_scalar(value.value)
    if isinstance(value, datetime):
        return as_utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bytes | bytearray):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return UNSUPPORTED
    item = getattr(value, "item", None)  # NumPy scalars and size-1 arrays
    if callable(item):
        try:
            return to_scalar(item())
        except (ValueError, TypeError):
            return UNSUPPORTED
    if isinstance(value, Sequence):
        return to_scalar(value[0]) if len(value) == 1 else UNSUPPORTED
    return str(value)


def as_utc(ts: datetime) -> datetime:
    """Naive datetimes are interpreted as UTC (never as machine-local time)."""
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def to_timestamp(value: datetime | int | float | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return as_utc(value).isoformat()
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    return None


def clean_features(features: Mapping[Any, Any]) -> dict[str, Scalar]:
    out: dict[str, Scalar] = {}
    for key, raw in features.items():
        try:  # one odd value must not cost the whole record: it just becomes "missing"
            value = to_scalar(raw)
        except Exception:
            value = None
        out[str(key)] = None if isinstance(value, _Unsupported) else value
    return out


def columns_to_json(data: Any) -> dict[str, list[Scalar]]:
    """Normalise a DataFrame-like / ``{col: values}`` / list-of-records into JSON columns."""
    if hasattr(data, "to_dict") and not isinstance(data, Mapping):  # pandas DataFrame
        data = data.to_dict(orient="list")
    if isinstance(data, Mapping):
        cols = {str(k): list(v) for k, v in data.items()}
    elif isinstance(data, Sequence) and all(isinstance(r, Mapping) for r in data):
        names = list(dict.fromkeys(k for r in data for k in r))
        cols = {n: [r.get(n) for r in data] for n in names}
    else:
        raise TypeError("expected a DataFrame, a {column: values} mapping or a list of dict rows")
    out: dict[str, list[Scalar]] = {}
    for name, values in cols.items():
        converted = [to_scalar(v) for v in values]
        out[name] = [None if isinstance(v, _Unsupported) else v for v in converted]
    return out
