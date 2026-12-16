import atexit
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

import httpx
import pytest

from driftguard import DriftGuardClient
from tests.conftest import FakeServer, MakeClient


class Color(Enum):
    RED = "red"


def _recording_register(sink: list[Any]) -> Any:
    def register(fn: Any, *args: Any, **kwargs: Any) -> Any:
        sink.append(fn)
        return fn

    return register


class Thing:
    def __str__(self) -> str:
        return "thing"


class Hostile:
    def __str__(self) -> str:
        raise RuntimeError("no")


# ------------------------------------------------------------------ non-blocking core


def test_log_prediction_never_touches_network_on_caller_thread(
    server: FakeServer, make_client: MakeClient
) -> None:
    server.gate = threading.Event()  # server "hangs"
    client = make_client(batch_size=10)
    start = time.perf_counter()
    for i in range(500):
        assert client.log_prediction({"x": i}, 0.5) is True
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5  # no I/O: the hung server did not slow the caller
    server.gate.set()
    assert client.flush(5)
    assert set(server.threads) == {"driftguard-sender"}
    assert client.stats.sent == 500


def test_flush_by_batch_size(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client(batch_size=5, flush_interval=60)
    for i in range(5):
        client.log_prediction({"x": i}, i)
    server.wait_for(1)
    req = server.ingest_requests()[0]
    assert req.headers["x-api-key"] == "dg_key"
    assert req.headers["content-type"] == "application/json"
    assert req.headers["user-agent"].startswith("driftguard-python/")
    assert [r["features"]["x"] for r in server.batches()[0]] == [0, 1, 2, 3, 4]


def test_flush_by_interval(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client(batch_size=100, flush_interval=0.05)
    for i in range(3):
        client.log_prediction({"x": i}, i)
    server.wait_for(1)
    assert len(server.records()) == 3
    assert client.stats.sent == 3


def test_interval_timer_starts_from_oldest_item(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client(batch_size=100, flush_interval=0.3)
    client.log_prediction({"x": 1}, 1)
    time.sleep(0.15)
    client.log_prediction({"x": 2}, 2)  # must not push the first one's deadline back
    server.wait_for(1, timeout=1.0)
    assert len(server.batches()[0]) == 2
    assert not server.requests[1:]  # a single request


def test_explicit_flush_sends_partial_batch_immediately(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client(batch_size=100, flush_interval=3600)
    client.log_prediction({"x": 1}, 1)
    client.log_prediction({"x": 2}, 2)
    assert client.flush(2.0) is True
    assert len(server.records()) == 2
    assert client.stats.queued == 0


def test_flush_returns_false_on_timeout(server: FakeServer, make_client: MakeClient) -> None:
    server.gate = threading.Event()
    client = make_client(batch_size=1)
    client.log_prediction({"x": 1}, 1)
    assert client.flush(0.1) is False
    server.gate.set()
    assert client.flush(3.0) is True


def test_order_is_preserved_across_batches(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client(batch_size=7, flush_interval=60)
    for i in range(50):
        client.log_prediction({"i": i}, i)
    client.flush(5)
    assert [r["features"]["i"] for r in server.records()] == list(range(50))
    assert all(len(b) <= 7 for b in server.batches())


def test_thread_safety_under_concurrent_logging(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client(batch_size=50)

    def work(t: int) -> None:
        for i in range(250):
            client.log_prediction({"t": t, "i": i}, 1)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert client.flush(10)
    assert client.stats.enqueued == client.stats.sent == 2000
    seen = {(r["features"]["t"], r["features"]["i"]) for r in server.records()}
    assert len(seen) == 2000


# ---------------------------------------------------------------------- sanitisation


def test_record_sanitisation(server: FakeServer, make_client: MakeClient) -> None:
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    client = make_client()
    features: dict[Any, Any] = {
        "nan": float("nan"),
        "inf": float("-inf"),
        "np_float": np.float32(1.5),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "pd_na": pd.NA,
        "nat": pd.NaT,
        "decimal": Decimal("2.5"),
        "enum": Color.RED,
        "dt": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        "bytes": b"abc",
        "one_elem": np.array([4.0]),
        "array": np.array([1.0, 2.0]),
        "dict": {"a": 1},
        "obj": Thing(),  # arbitrary object -> str()
        "hostile": Hostile(),  # str() raises -> missing, record survives
        3: "non-str key",
    }
    client.log_prediction(features, np.float64(0.25), actual_label=np.int64(1))
    client.flush(3)
    f = server.records()[0]["features"]
    assert f["nan"] is None and f["inf"] is None and f["pd_na"] is None and f["nat"] is None
    assert f["np_float"] == 1.5 and type(f["np_float"]) is float
    assert f["np_int"] == 7 and f["np_bool"] is True
    assert f["decimal"] == 2.5 and f["enum"] == "red"
    assert f["dt"] == "2026-01-02T03:04:05+00:00" and f["bytes"] == "abc"
    assert f["one_elem"] == 4.0
    assert f["array"] is None and f["dict"] is None  # unsupported -> missing, not a crash
    assert f["obj"] == "thing" and f["hostile"] is None
    assert f["3"] == "non-str key"
    rec = server.records()[0]
    assert rec["prediction"] == 0.25 and rec["actual_label"] == 1


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), {"a": 1}, [1, 2]])
def test_unusable_prediction_is_dropped_locally(
    server: FakeServer, make_client: MakeClient, bad: Any
) -> None:
    client = make_client()
    assert client.log_prediction({"x": 1}, bad) is False
    assert client.log_prediction({"x": 1}, 0.5) is True
    client.flush(3)
    assert len(server.records()) == 1  # the bad row cannot poison the batch
    assert client.stats.dropped == 1


def test_timestamp_and_latency(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()
    aware = datetime(2026, 5, 1, 12, 0, tzinfo=timezone(timedelta(hours=3)))
    client.log_prediction({"x": 1}, 1, timestamp=aware, latency_ms=12.5)
    client.log_prediction({"x": 2}, 2, timestamp=datetime(2026, 5, 1, 12, 0), latency_ms=-1)
    client.log_prediction({"x": 3}, 3, timestamp=1_767_225_600, latency_ms=float("nan"))
    client.log_prediction({"x": 4}, 4)
    client.flush(3)
    r1, r2, r3, r4 = server.records()
    assert r1["timestamp"] == "2026-05-01T09:00:00+00:00" and r1["latency_ms"] == 12.5
    assert r2["timestamp"] == "2026-05-01T12:00:00+00:00"  # naive == UTC
    assert "latency_ms" not in r2 and "latency_ms" not in r3
    assert r3["timestamp"].startswith("2026-01-01T00:00:00")
    assert "timestamp" not in r4
    assert "actual_label" not in r4


def test_log_prediction_never_raises(make_client: MakeClient) -> None:
    client = make_client()
    assert client.log_prediction(None, 1) is False  # type: ignore[arg-type]
    assert client.log_prediction(42, 1) is False  # type: ignore[arg-type]

    assert client.log_prediction({"x": Hostile()}, 1) is True  # degrades to a null feature
    assert client.log_prediction({"x": 1}, Hostile()) is False  # unusable prediction


# ------------------------------------------------------------- retry / resilience


def test_retries_5xx_then_succeeds(server: FakeServer, make_client: MakeClient) -> None:
    server.script.extend([500, 503])
    client = make_client()
    client.log_prediction({"x": 1}, 1)
    assert client.flush(5)
    assert len(server.ingest_requests()) == 3
    bodies = {r.content for r in server.ingest_requests()}
    assert len(bodies) == 1  # the same payload is re-sent
    s = client.stats
    assert (s.sent, s.retries, s.failed, s.batches) == (1, 2, 0, 1)


def test_retries_network_errors_and_429(server: FakeServer, make_client: MakeClient) -> None:
    server.script.extend([httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), 429])
    client = make_client(max_retries=5)
    client.log_prediction({"x": 1}, 1)
    assert client.flush(5)
    assert client.stats.sent == 1 and client.stats.retries == 3


def test_retry_after_header_is_honoured_but_capped(
    server: FakeServer, make_client: MakeClient
) -> None:
    server.script.append(httpx.Response(429, headers={"Retry-After": "3600"}))
    client = make_client(backoff_max=0.05)
    client.log_prediction({"x": 1}, 1)
    start = time.monotonic()
    assert client.flush(5)
    assert time.monotonic() - start < 2  # capped by backoff_max, not an hour
    assert client.stats.sent == 1


def test_backoff_grows_exponentially(
    server: FakeServer, make_client: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.script.extend([500, 500, 500, 500])
    client = make_client(backoff_base=1.0, backoff_max=100.0, max_retries=4)
    delays: list[float] = []

    def fake_wait(timeout: float | None = None) -> bool:
        delays.append(timeout or 0.0)
        return False

    monkeypatch.setattr(client._stop, "wait", fake_wait)
    client.log_prediction({"x": 1}, 1)
    assert client.flush(5)
    assert len(delays) == 4
    for n, d in enumerate(delays):  # base * 2**n, jittered into [50%, 100%]
        assert 0.5 * 2**n <= d <= 1.0 * 2**n


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_are_not_retried(
    server: FakeServer, make_client: MakeClient, status: int
) -> None:
    lost: list[tuple[str, int]] = []
    server.script.append(status)
    client = make_client(on_error=lambda msg, n: lost.append((msg, n)))
    client.log_prediction({"x": 1}, 1)
    client.log_prediction({"x": 2}, 2)
    assert client.flush(3)
    assert len(server.ingest_requests()) == 1
    assert client.stats.failed == 2 and client.stats.retries == 0
    assert lost and lost[0][1] == 2 and f"HTTP {status}" in lost[0][0]
    # The client keeps working after a rejected batch.
    client.log_prediction({"x": 3}, 3)
    assert client.flush(3) and client.stats.sent == 1


def test_server_down_is_silent_and_bounded(
    server: FakeServer, make_client: MakeClient, caplog: pytest.LogCaptureFixture
) -> None:
    server.script.extend([httpx.ConnectError("refused")] * 40)
    client = make_client(batch_size=2, max_retries=2)
    with caplog.at_level(logging.DEBUG, logger="driftguard"):
        for i in range(6):
            assert client.log_prediction({"x": i}, i) is True  # the app is unaffected
        assert client.flush(10)
    s = client.stats
    assert s.sent == 0 and s.failed == 6 and s.dropped == 0
    assert s.retries == 6  # 3 batches x 2 retries
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1  # one warning per outage, not per batch


def test_recovery_is_logged_and_resets_warning(
    server: FakeServer, make_client: MakeClient, caplog: pytest.LogCaptureFixture
) -> None:
    server.script.extend([400])
    client = make_client(batch_size=1)
    with caplog.at_level(logging.INFO, logger="driftguard"):
        client.log_prediction({"x": 1}, 1)
        assert client.flush(3)
        client.log_prediction({"x": 2}, 2)
        assert client.flush(3)
    assert any("restored" in r.message for r in caplog.records)


def test_on_error_hook_exceptions_do_not_kill_the_sender(
    server: FakeServer, make_client: MakeClient
) -> None:
    def boom(msg: str, n: int) -> None:
        raise RuntimeError("hook bug")

    server.script.append(400)
    client = make_client(on_error=boom, batch_size=1)
    client.log_prediction({"x": 1}, 1)
    assert client.flush(3)
    client.log_prediction({"x": 2}, 2)
    assert client.flush(3)
    assert client.stats.sent == 1


# ------------------------------------------------------------ bounded memory / close


def test_queue_is_bounded_and_never_blocks(server: FakeServer, make_client: MakeClient) -> None:
    server.gate = threading.Event()
    client = make_client(batch_size=1, max_queue_size=20, flush_interval=60)
    results = [client.log_prediction({"x": i}, i) for i in range(200)]
    assert results.count(False) >= 150  # beyond the bound everything is dropped
    assert client.stats.dropped == results.count(False)
    assert client.stats.queued <= 21  # buffer + the one in flight
    server.gate.set()
    assert client.flush(5)
    assert client.stats.sent == results.count(True)


def test_close_flushes_remaining_and_rejects_new(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client(batch_size=100, flush_interval=3600)
    for i in range(10):
        client.log_prediction({"x": i}, i)
    client.close()
    assert len(server.records()) == 10
    assert client.log_prediction({"x": 99}, 1) is False
    assert client.stats.dropped == 1
    client.close()  # idempotent


def test_close_with_dead_server_does_not_hang(server: FakeServer, make_client: MakeClient) -> None:
    server.script.extend([httpx.ConnectError("down")] * 100)
    client = make_client(batch_size=5, flush_interval=3600, max_retries=10, backoff_base=30)
    for i in range(20):
        client.log_prediction({"x": i}, i)
    start = time.monotonic()
    client.close(timeout=3.0)
    assert time.monotonic() - start < 2.5  # one attempt per batch, no 30 s backoff sleeps
    assert client.stats.sent == 0


def test_close_interrupts_a_backoff_sleep(server: FakeServer, make_client: MakeClient) -> None:
    server.script.extend([httpx.ConnectError("down")] * 100)
    client = make_client(batch_size=1, max_retries=5, backoff_base=30.0, backoff_max=60.0)
    client.log_prediction({"x": 1}, 1)
    server.wait_for(1)
    time.sleep(0.05)  # sender is now sleeping ~15-30 s before the retry
    start = time.monotonic()
    client.close(timeout=3.0)
    assert time.monotonic() - start < 2.0


def test_context_manager_flushes(server: FakeServer, make_client: MakeClient) -> None:
    with make_client(flush_interval=3600) as client:
        client.log_prediction({"x": 1}, 1)
    assert len(server.records()) == 1


def test_atexit_hook_registered_and_removed(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    registered: list[Any] = []
    monkeypatch.setattr(atexit, "register", _recording_register(registered))
    removed: list[Any] = []
    monkeypatch.setattr(atexit, "unregister", lambda fn: removed.append(fn))
    client = DriftGuardClient(
        "http://dg.test", "k", flush_interval=3600, transport=httpx.MockTransport(server)
    )
    assert len(registered) == 1
    client.log_prediction({"x": 1}, 1)
    registered[0]()  # simulate interpreter exit
    assert len(server.records()) == 1
    assert removed == registered  # explicit close() would also unregister


def test_atexit_hook_does_not_keep_client_alive(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import weakref

    registered: list[Any] = []
    monkeypatch.setattr(atexit, "register", _recording_register(registered))
    client = DriftGuardClient("http://dg.test", "k", transport=httpx.MockTransport(server))
    ref = weakref.ref(client)
    client.close()
    del client
    gc.collect()
    assert ref() is None
    registered[0]()  # callback after GC must be a harmless no-op


def test_constructor_validation() -> None:
    bad: list[dict[str, Any]] = [
        {"batch_size": 0},
        {"batch_size": 1001},
        {"flush_interval": 0},
        {"max_queue_size": 0},
        {"max_retries": -1},
        {"timeout": 0},
        {"backoff_base": -1},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            DriftGuardClient("http://x", "k", register_atexit=False, **kwargs)


def test_sender_thread_survives_unexpected_errors(
    server: FakeServer, make_client: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client(batch_size=1)
    real = client._post
    calls = {"n": 0}

    def flaky(body: bytes) -> tuple[str, float | None, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("unexpected")
        return real(body)

    monkeypatch.setattr(client, "_post", flaky)
    client.log_prediction({"x": 1}, 1)
    client.flush(3)
    client.log_prediction({"x": 2}, 2)
    assert client.flush(3)
    assert client.stats.sent == 1
