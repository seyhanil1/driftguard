import asyncio
import inspect
import time
from typing import Any

import pytest

from tests.conftest import FakeServer, MakeClient


def test_decorator_logs_features_prediction_and_latency(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client()

    @client.track_prediction
    def score(income: float, job: str) -> float:
        time.sleep(0.02)
        return 0.3

    assert score(52_000.0, job="salaried") == 0.3
    client.flush(3)
    [rec] = server.records()
    assert rec["features"] == {"income": 52_000.0, "job": "salaried"}
    assert rec["prediction"] == 0.3
    assert 15 <= rec["latency_ms"] < 500


def test_single_mapping_argument_is_the_feature_dict(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client()

    @client.track_prediction
    def score(row: dict[str, Any]) -> float:
        return 0.9

    score({"a": 1, "b": "x"})
    client.flush(3)
    assert server.records()[0]["features"] == {"a": 1, "b": "x"}


def test_series_like_argument(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()

    class Row:
        def to_dict(self) -> dict[str, Any]:
            return {"a": 1.5}

    @client.track_prediction
    def score(row: Row) -> float:
        return 0.1

    score(Row())
    client.flush(3)
    assert server.records()[0]["features"] == {"a": 1.5}


def test_methods_skip_self(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()

    class Model:
        @client.track_prediction
        def predict(self, x: float) -> float:
            return x * 2

    assert Model().predict(2.0) == 4.0
    client.flush(3)
    assert server.records()[0]["features"] == {"x": 2.0}
    assert server.records()[0]["prediction"] == 4.0


def test_custom_extractors(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()

    @client.track_prediction(
        features=lambda payload, **_: payload["f"], prediction=lambda out: out["score"]
    )
    def score(payload: dict[str, Any], verbose: bool = False) -> dict[str, float]:
        return {"score": 0.77}

    score({"f": {"k": 1}}, verbose=True)
    client.flush(3)
    rec = server.records()[0]
    assert rec["features"] == {"k": 1} and rec["prediction"] == 0.77


def test_single_element_results_are_unwrapped(server: FakeServer, make_client: MakeClient) -> None:
    np = pytest.importorskip("numpy")
    client = make_client()

    @client.track_prediction
    def a(x: int) -> Any:
        return np.array([0.25])

    @client.track_prediction
    def b(x: int) -> Any:
        return [0.5]

    a(1)
    b(1)
    client.flush(3)
    assert [r["prediction"] for r in server.records()] == [0.25, 0.5]


def test_exceptions_propagate_and_are_not_logged(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client()

    @client.track_prediction
    def score(x: int) -> float:
        raise ZeroDivisionError("model bug")

    with pytest.raises(ZeroDivisionError, match="model bug"):
        score(1)
    client.flush(3)
    assert server.records() == []


def test_tracking_failures_never_affect_the_caller(
    server: FakeServer, make_client: MakeClient
) -> None:
    client = make_client()

    def bad_features(*a: Any, **k: Any) -> dict[str, Any]:
        raise RuntimeError("extractor bug")

    @client.track_prediction(features=bad_features)
    def one(x: int) -> int:
        return x + 1

    def bad_prediction(result: Any) -> Any:
        raise RuntimeError("extractor bug")

    @client.track_prediction(prediction=bad_prediction)
    def two(x: int) -> int:
        return x + 1

    assert one(1) == 2 and two(1) == 2
    client.flush(3)
    assert server.records() == []

    client.close()

    @client.track_prediction  # logging into a closed client is a no-op, not an error
    def three(x: int) -> int:
        return x

    assert three(5) == 5


def test_metadata_and_signature_are_preserved(make_client: MakeClient) -> None:
    client = make_client()

    @client.track_prediction
    def score(income: float, *, job: str = "x") -> float:
        """Docstring."""
        return 1.0

    assert score.__name__ == "score" and score.__doc__ == "Docstring."
    assert list(inspect.signature(score).parameters) == ["income", "job"]


async def test_async_functions(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()

    @client.track_prediction
    async def score(x: float) -> float:
        await asyncio.sleep(0.02)
        return x / 2

    assert inspect.iscoroutinefunction(score)
    assert await score(3.0) == 1.5
    client.flush(3)
    rec = server.records()[0]
    assert rec["features"] == {"x": 3.0} and rec["prediction"] == 1.5
    assert rec["latency_ms"] >= 15


async def test_async_exceptions_propagate(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()

    @client.track_prediction
    async def score(x: float) -> float:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        await score(1.0)
    client.flush(3)
    assert server.records() == []
