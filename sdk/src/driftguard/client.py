"""Non-blocking DriftGuard client.

``log_prediction`` only appends to an in-memory buffer (microseconds, never raises, never
touches the network). A single daemon thread drains the buffer in batches and POSTs them
to ``/v1/ingest`` with exponential backoff. If the server is down, predictions are retried
a bounded number of times and then dropped (counted in ``stats``); the host application is
never slowed down, blocked or crashed.
"""

import atexit
import functools
import inspect
import json
import logging
import math
import random
import threading
import time
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ParamSpec, TypeVar, cast, overload

import httpx

from ._convert import (
    _Unsupported,
    clean_features,
    columns_to_json,
    to_scalar,
    to_timestamp,
)
from .errors import DriftGuardAPIError, DriftGuardConnectionError

__all__ = ["ClientStats", "DriftGuardClient"]

P = ParamSpec("P")
R = TypeVar("R")

PREDICTION_FEATURE = "__prediction__"
MAX_SERVER_BATCH = 1000
MAX_REFERENCE_ROWS = 100_000
USER_AGENT = "driftguard-python/0.2.0"
_RETRYABLE_STATUS = frozenset({408, 425, 429})

FeaturesFn = Callable[..., Mapping[str, Any]]
ErrorHook = Callable[[str, int], None]

log = logging.getLogger("driftguard")


@dataclass(frozen=True, slots=True)
class ClientStats:
    enqueued: int  # accepted into the buffer
    sent: int  # acknowledged by the server
    dropped: int  # rejected locally (buffer full / invalid / client closed) or lost at shutdown
    failed: int  # given up on after retries or permanently rejected by the server
    retries: int  # extra send attempts
    batches: int  # successful batch POSTs
    queued: int  # currently waiting in the buffer (+ the batch in flight)


class DriftGuardClient:
    """Thread-safe, non-blocking prediction logger.

    Parameters
    ----------
    api_url: base URL of the DriftGuard API, e.g. ``http://127.0.0.1:8000``.
    api_key: the model's API key (``X-API-Key``), returned once at registration.
    model_id: needed only for ``upload_reference`` / ``get_drift`` / ``list_alerts``.
    batch_size: flush when this many predictions are buffered (1..1000).
    flush_interval: ...or when the oldest buffered prediction is this many seconds old.
    max_queue_size: buffer bound; beyond it new predictions are dropped (never blocks).
    max_retries: extra attempts per batch after the first failure (exponential backoff,
        ``backoff_base * 2**n`` capped at ``backoff_max``, with jitter; ``Retry-After`` honoured).
    timeout: per-request timeout in seconds.
    on_error: optional ``callback(message, lost_predictions)`` invoked when predictions are
        lost; exceptions raised by it are swallowed.
    register_atexit: flush (best effort, one attempt per batch) when the interpreter exits.
    transport: custom ``httpx`` transport (tests).
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        *,
        model_id: str | None = None,
        batch_size: int = 100,
        flush_interval: float = 2.0,
        max_queue_size: int = 10_000,
        max_retries: int = 5,
        backoff_base: float = 0.5,
        backoff_max: float = 30.0,
        timeout: float = 5.0,
        on_error: ErrorHook | None = None,
        register_atexit: bool = True,
        transport: httpx.BaseTransport | None = None,
        start: bool = True,
    ) -> None:
        if not 1 <= batch_size <= MAX_SERVER_BATCH:
            raise ValueError(f"batch_size must be in 1..{MAX_SERVER_BATCH}")
        if flush_interval <= 0 or max_queue_size < 1 or max_retries < 0 or timeout <= 0:
            raise ValueError("invalid flush_interval / max_queue_size / max_retries / timeout")
        if backoff_base < 0 or backoff_max < 0:
            raise ValueError("backoff values must be >= 0")
        self.model_id = model_id
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._max_queue = max_queue_size
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._on_error = on_error
        self._http = httpx.Client(
            base_url=api_url.rstrip("/"),
            headers={"X-API-Key": api_key, "User-Agent": USER_AGENT},
            timeout=timeout,
            transport=transport,
        )

        self._cv = threading.Condition()
        self._buf: deque[tuple[float, dict[str, Any]]] = deque()
        self._in_flight = 0
        self._flush_waiters = 0
        self._closing = False
        self._closed = False
        self._stop = threading.Event()
        self._counters = {"enqueued": 0, "sent": 0, "dropped": 0, "failed": 0, "retries": 0,
                          "batches": 0}  # fmt: skip
        self._degraded = False

        self._thread = threading.Thread(target=self._run, name="driftguard-sender", daemon=True)
        self._atexit_cb: Callable[[], None] | None = None
        if start:
            self._thread.start()
        if register_atexit:
            ref = weakref.ref(self)

            def _at_exit() -> None:
                client = ref()
                if client is not None:
                    client.close(timeout=5.0)

            self._atexit_cb = _at_exit
            atexit.register(_at_exit)

    # ------------------------------------------------------------------ public: logging

    def log_prediction(
        self,
        features: Mapping[str, Any],
        prediction: Any,
        *,
        actual_label: Any = None,
        latency_ms: float | None = None,
        timestamp: datetime | float | None = None,
    ) -> bool:
        """Queue one prediction. Returns ``True`` if queued, ``False`` if dropped.

        Never blocks on I/O and never raises. NaN/inf/NA values become ``null`` (missing).
        ``timestamp`` (aware ``datetime`` or epoch seconds; naive = UTC) defaults to the
        server's receive time; set it when replaying historical traffic.
        """
        try:
            record = self._build_record(features, prediction, actual_label, latency_ms, timestamp)
        except Exception:
            log.debug("could not serialise prediction; dropped", exc_info=True)
            record = None
        with self._cv:
            if record is None or self._closing or len(self._buf) >= self._max_queue:
                self._counters["dropped"] += 1
                return False
            self._buf.append((time.monotonic(), record))
            self._counters["enqueued"] += 1
            if len(self._buf) >= self._batch_size:
                self._cv.notify_all()
            elif len(self._buf) == 1:
                self._cv.notify_all()  # wake the worker so it can arm the flush timer
        return True

    @staticmethod
    def _build_record(
        features: Mapping[str, Any],
        prediction: Any,
        actual_label: Any,
        latency_ms: float | None,
        timestamp: datetime | float | None,
    ) -> dict[str, Any] | None:
        pred = to_scalar(prediction)
        if pred is None or isinstance(pred, _Unsupported):
            return None  # the server requires a concrete prediction; one bad row must not
            # poison a whole batch
        label = to_scalar(actual_label)
        record: dict[str, Any] = {
            "features": clean_features(features),
            "prediction": pred,
            "actual_label": None if isinstance(label, _Unsupported) else label,
        }
        if latency_ms is not None and math.isfinite(latency_ms) and latency_ms >= 0:
            record["latency_ms"] = float(latency_ms)
        ts = to_timestamp(timestamp)
        if ts is not None:
            record["timestamp"] = ts
        if record["actual_label"] is None:
            del record["actual_label"]
        return record

    @overload
    def track_prediction(self, func: Callable[P, R], /) -> Callable[P, R]: ...

    @overload
    def track_prediction(
        self,
        func: None = None,
        /,
        *,
        features: FeaturesFn | None = None,
        prediction: Callable[[Any], Any] | None = None,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]: ...

    def track_prediction(
        self,
        func: Callable[P, R] | None = None,
        /,
        *,
        features: FeaturesFn | None = None,
        prediction: Callable[[Any], Any] | None = None,
    ) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator: log every call of a predict function, with measured ``latency_ms``.

        ``@client.track_prediction`` — the features are the call's arguments (a single
        mapping/Series argument is used as-is, otherwise ``{param_name: value}``) and the
        prediction is the return value. Customise with ``features=`` (called with the same
        arguments as the function) and ``prediction=`` (called with the return value).
        Works for sync and ``async def`` functions. Exceptions of the wrapped function
        propagate untouched and are not logged; tracking failures never affect the caller.
        """

        def decorate(fn: Callable[P, R]) -> Callable[P, R]:
            sig = inspect.signature(fn)

            def extract(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Mapping[str, Any]:
                if features is not None:
                    return features(*args, **kwargs)
                return _default_features(sig, args, kwargs)

            def record(
                feats: Mapping[str, Any] | None, result: Any, started: float, ended: float
            ) -> None:
                if feats is None:
                    return
                try:
                    pred = prediction(result) if prediction is not None else _unwrap(result)
                    self.log_prediction(feats, pred, latency_ms=(ended - started) * 1000.0)
                except Exception:
                    log.debug("track_prediction: logging failed", exc_info=True)

            def safe_extract(
                args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> Mapping[str, Any] | None:
                try:
                    return dict(extract(args, kwargs))
                except Exception:
                    log.debug("track_prediction: feature extraction failed", exc_info=True)
                    return None

            if inspect.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                    feats = safe_extract(args, dict(kwargs))
                    started = time.perf_counter()
                    result = await cast(Callable[P, Awaitable[Any]], fn)(*args, **kwargs)
                    record(feats, result, started, time.perf_counter())
                    return result

                return cast(Callable[P, R], async_wrapper)

            @functools.wraps(fn)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                feats = safe_extract(args, dict(kwargs))
                started = time.perf_counter()
                result = fn(*args, **kwargs)
                record(feats, result, started, time.perf_counter())
                return result

            return wrapper

        return decorate if func is None else decorate(func)

    # ---------------------------------------------------------- public: explicit calls

    def upload_reference(
        self,
        data: Any,
        *,
        predictions: Sequence[Any] | None = None,
        features: Sequence[str] | None = None,
        max_rows: int = MAX_REFERENCE_ROWS,
    ) -> dict[str, Any]:
        """Set the reference (training/baseline) distributions of the model.

        ``data`` is a pandas ``DataFrame``, a ``{column: values}`` mapping or a list of dict
        rows. ``features`` restricts which columns are uploaded; ``predictions`` (model
        outputs on the same rows) additionally enables *prediction drift* monitoring.
        More than ``max_rows`` rows are uniformly down-sampled (seeded, reproducible).
        Raises ``DriftGuardError`` subclasses on failure.
        """
        columns = columns_to_json(data)
        if features is not None:
            missing = [f for f in features if f not in columns]
            if missing:
                raise ValueError(f"columns not found in data: {missing}")
            columns = {f: columns[f] for f in features}
        if predictions is not None:
            columns[PREDICTION_FEATURE] = columns_to_json({PREDICTION_FEATURE: list(predictions)})[
                PREDICTION_FEATURE
            ]
        n_rows = {len(v) for v in columns.values()}
        if len(n_rows) > 1:
            raise ValueError("all columns (and predictions) must have the same length")
        if n_rows and max(n_rows) > max_rows:
            idx = sorted(random.Random(0).sample(range(max(n_rows)), max_rows))
            columns = {k: [v[i] for i in idx] for k, v in columns.items()}
        result = self._call(
            "POST", f"/v1/models/{self._need_model_id()}/reference", json={"data": columns}
        )
        return cast(dict[str, Any], result)

    def get_drift(
        self,
        *,
        window_hours: int = 24,
        as_of: datetime | None = None,
        persist: bool = True,
        max_samples: int = 10_000,
    ) -> dict[str, Any]:
        """Evaluate drift of the window ``(as_of - window_hours, as_of]`` now (default now)."""
        params: dict[str, Any] = {
            "window_hours": window_hours,
            "persist": str(persist).lower(),
            "max_samples": max_samples,
        }
        if as_of is not None:
            params["as_of"] = to_timestamp(as_of)
        return cast(
            dict[str, Any],
            self._call("GET", f"/v1/models/{self._need_model_id()}/drift", params=params),
        )

    def list_alerts(self, state: str | None = None) -> list[dict[str, Any]]:
        """Alerts of this model; ``state`` in ``open | acknowledged | resolved`` (default all)."""
        params = {"state": state} if state else {}
        result = self._call("GET", f"/v1/models/{self._need_model_id()}/alerts", params=params)
        return cast(list[dict[str, Any]], result)

    def get_overview(self, window_hours: int = 24) -> dict[str, Any]:
        """Headline numbers: traffic, latency (avg / p95), latest drift status, open alerts."""
        return cast(
            dict[str, Any],
            self._call(
                "GET",
                f"/v1/models/{self._need_model_id()}/overview",
                params={"window_hours": window_hours},
            ),
        )

    def acknowledge_alert(self, alert_id: int) -> dict[str, Any]:
        return cast(dict[str, Any], self._call("POST", f"/v1/alerts/{alert_id}/acknowledge"))

    # ---------------------------------------------------------------- flush / lifecycle

    def flush(self, timeout: float | None = 10.0) -> bool:
        """Block until everything buffered so far has been sent or given up on.

        Returns ``True`` if the buffer drained within ``timeout``. Not needed in normal
        operation; useful before exiting a script or in tests.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            self._flush_waiters += 1
            self._cv.notify_all()
            try:
                while self._buf or self._in_flight:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    if not self._thread.is_alive():
                        return False
                    self._cv.wait(timeout=0.1 if remaining is None else min(remaining, 0.1))
                return True
            finally:
                self._flush_waiters -= 1

    def close(self, timeout: float = 5.0) -> None:
        """Flush what is buffered (one attempt per batch, no backoff) and stop. Idempotent."""
        with self._cv:
            if self._closed:
                return
            self._closing = True
            self._stop.set()
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout)
        with self._cv:
            lost = len(self._buf)
            if lost:
                self._buf.clear()
                self._counters["dropped"] += lost
            self._closed = True
        if lost:
            self._report(f"{lost} predictions were still buffered at shutdown", lost)
        self._http.close()
        if self._atexit_cb is not None:
            atexit.unregister(self._atexit_cb)
            self._atexit_cb = None

    def __enter__(self) -> "DriftGuardClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def stats(self) -> ClientStats:
        with self._cv:
            return ClientStats(queued=len(self._buf) + self._in_flight, **self._counters)

    # --------------------------------------------------------------------- internals

    def _need_model_id(self) -> str:
        if not self.model_id:
            raise ValueError("this call needs DriftGuardClient(model_id=...)")
        return self.model_id

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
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

    def _next_batch(self) -> list[dict[str, Any]] | None:
        """Wait for a batch that is due; ``None`` means shut down."""
        with self._cv:
            while True:
                if self._closing and not self._buf:
                    return None
                if self._buf:
                    now = time.monotonic()
                    due = self._buf[0][0] + self._flush_interval
                    if (
                        len(self._buf) >= self._batch_size
                        or self._flush_waiters
                        or self._closing
                        or now >= due
                    ):
                        n = min(self._batch_size, len(self._buf))
                        batch = [self._buf.popleft()[1] for _ in range(n)]
                        self._in_flight = n
                        return batch
                    self._cv.wait(due - now)
                else:
                    self._cv.wait()

    def _run(self) -> None:
        while True:
            try:
                batch = self._next_batch()
                if batch is None:
                    return
                try:
                    self._send(batch)
                finally:
                    with self._cv:
                        self._in_flight = 0
                        self._cv.notify_all()
            except Exception:  # the sender thread must never die
                log.exception("driftguard sender crashed; continuing")

    def _send(self, batch: list[dict[str, Any]]) -> None:
        try:
            body = json.dumps({"predictions": batch}, allow_nan=False).encode()
        except (TypeError, ValueError):
            self._lose(len(batch), "batch is not JSON-serialisable")
            return
        attempt = 0
        while True:
            verdict, retry_after, reason = self._post(body)
            if verdict == "ok":
                with self._cv:
                    self._counters["sent"] += len(batch)
                    self._counters["batches"] += 1
                if self._degraded:
                    self._degraded = False
                    log.info("driftguard: connection restored")
                return
            if verdict == "drop":
                self._lose(len(batch), reason)
                return
            if self._closing or attempt >= self._max_retries:
                self._lose(len(batch), f"{reason} (gave up after {attempt + 1} attempts)")
                return
            with self._cv:
                self._counters["retries"] += 1
            delay = min(self._backoff_max, self._backoff_base * 2**attempt)
            delay = delay / 2 + random.uniform(0, delay / 2)  # jitter, never exactly 0
            if retry_after is not None:
                delay = min(self._backoff_max, max(delay, retry_after))
            attempt += 1
            self._stop.wait(delay)

    def _post(self, body: bytes) -> tuple[str, float | None, str]:
        """One attempt -> (``ok`` | ``retry`` | ``drop``, retry_after_seconds, reason)."""
        try:
            resp = self._http.post(
                "/v1/ingest", content=body, headers={"Content-Type": "application/json"}
            )
        except httpx.HTTPError as exc:
            return "retry", None, f"{type(exc).__name__}: {exc}"[:200]
        code = resp.status_code
        if 200 <= code < 300:
            return "ok", None, ""
        reason = f"HTTP {code}: {resp.text[:200]}"
        if code >= 500 or code in _RETRYABLE_STATUS:
            retry_after: float | None = None
            header = resp.headers.get("retry-after")
            if header is not None:
                try:
                    retry_after = max(0.0, float(header))
                except ValueError:
                    retry_after = None
            return "retry", retry_after, reason
        return "drop", None, reason  # 4xx: retrying the same payload cannot succeed

    def _lose(self, n: int, reason: str) -> None:
        with self._cv:
            self._counters["failed"] += n
        self._report(reason, n)

    def _report(self, reason: str, n: int) -> None:
        # First failure of an outage at WARNING, the rest at DEBUG: no log storms.
        if not self._degraded:
            self._degraded = True
            log.warning("driftguard: %d prediction(s) lost - %s", n, reason)
        else:
            log.debug("driftguard: %d prediction(s) lost - %s", n, reason)
        if self._on_error is not None:
            try:
                self._on_error(reason, n)
            except Exception:
                log.debug("on_error hook raised", exc_info=True)


def _unwrap(result: Any) -> Any:
    """``np.array([0.7])`` / ``[0.7]`` -> ``0.7``; anything else unchanged."""
    if not isinstance(result, str | bytes | Mapping):
        try:
            if len(result) == 1:
                return result[0]
        except TypeError:
            pass
    return result


def _default_features(
    sig: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Mapping[str, Any]:
    bound = sig.bind_partial(*args, **kwargs).arguments
    params = {k: v for k, v in bound.items() if k not in ("self", "cls")}
    if len(params) == 1:
        (only,) = params.values()
        if isinstance(only, Mapping):
            return only
        to_dict = getattr(only, "to_dict", None)  # pandas Series / single-row frames
        if callable(to_dict):
            as_dict = to_dict()
            if isinstance(as_dict, Mapping):
                return as_dict
    return params
