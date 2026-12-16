import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from driftguard import DriftGuardClient


class FakeServer:
    """Scriptable ``httpx.MockTransport`` handler.

    ``script`` entries are consumed one per request: an ``int`` is a status code, an
    ``Exception`` instance is raised, an ``httpx.Response`` is returned as-is. Once the
    script is empty requests succeed (201). ``gate`` blocks handlers until set.
    """

    def __init__(self, script: list[Any] | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.threads: list[str] = []
        self.script: deque[Any] = deque(script or [])
        self.gate: threading.Event | None = None
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.requests.append(request)
            self.threads.append(threading.current_thread().name)
            step = self.script.popleft() if self.script else None
        if self.gate is not None:
            self.gate.wait(5)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, httpx.Response):
            return step
        if isinstance(step, int):
            return httpx.Response(step, text=f"scripted {step}")
        return httpx.Response(201, json={"accepted": 1})

    def ingest_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == "/v1/ingest"]

    def batches(self) -> list[list[dict[str, Any]]]:
        return [json.loads(r.content)["predictions"] for r in self.ingest_requests()]

    def records(self) -> list[dict[str, Any]]:
        return [rec for batch in self.batches() for rec in batch]

    def wait_for(self, n_requests: int, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while len(self.ingest_requests()) < n_requests:
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"expected {n_requests} ingest requests, saw {len(self.ingest_requests())}"
                )
            time.sleep(0.005)


MakeClient = Callable[..., DriftGuardClient]


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def make_client(server: FakeServer) -> Iterator[MakeClient]:
    created: list[DriftGuardClient] = []

    def factory(**kwargs: Any) -> DriftGuardClient:
        defaults: dict[str, Any] = {
            "model_id": "m-1",
            "flush_interval": 0.05,
            "backoff_base": 0.001,
            "backoff_max": 0.01,
            "register_atexit": False,
            "transport": httpx.MockTransport(server),
        }
        client = DriftGuardClient("http://dg.test", "dg_key", **{**defaults, **kwargs})
        created.append(client)
        return client

    yield factory
    for c in created:
        c.close(timeout=2.0)
