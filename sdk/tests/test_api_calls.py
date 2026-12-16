import json
from typing import Any

import httpx
import pytest

from driftguard import (
    DriftGuardAdmin,
    DriftGuardAPIError,
    DriftGuardClient,
    DriftGuardConnectionError,
)
from driftguard._convert import columns_to_json, to_scalar, to_timestamp
from tests.conftest import FakeServer, MakeClient


def last_json(server: FakeServer) -> Any:
    return json.loads(server.requests[-1].content)


# ---------------------------------------------------------------- upload_reference


def test_upload_reference_columns_and_predictions(
    server: FakeServer, make_client: MakeClient
) -> None:
    server.script.append(httpx.Response(200, json={"reference_features": ["a", "__prediction__"]}))
    client = make_client(model_id="abc")
    out = client.upload_reference(
        {"a": [1.0, float("nan"), 3.0], "b": ["x", None, "z"]}, predictions=[0.1, 0.2, 0.3]
    )
    assert out == {"reference_features": ["a", "__prediction__"]}
    req = server.requests[-1]
    assert req.method == "POST" and req.url.path == "/v1/models/abc/reference"
    assert req.headers["x-api-key"] == "dg_key"
    assert last_json(server) == {
        "data": {
            "a": [1.0, None, 3.0],
            "b": ["x", None, "z"],
            "__prediction__": [0.1, 0.2, 0.3],
        }
    }


def test_upload_reference_rows_features_subset(server: FakeServer, make_client: MakeClient) -> None:
    server.script.append(httpx.Response(200, json={}))
    client = make_client()
    client.upload_reference([{"a": 1, "b": 2}, {"a": 3}], features=["a"])
    assert last_json(server) == {"data": {"a": [1, 3]}}


def test_upload_reference_dataframe(server: FakeServer, make_client: MakeClient) -> None:
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    server.script.append(httpx.Response(200, json={}))
    df = pd.DataFrame(
        {
            "income": np.array([1.0, np.nan, 3.0]),
            "n": pd.array([1, None, 3], dtype="Int64"),
            "job": ["a", "b", None],
        }
    )
    make_client().upload_reference(df)
    assert last_json(server)["data"] == {
        "income": [1.0, None, 3.0],
        "n": [1, None, 3],
        "job": ["a", "b", None],
    }


def test_upload_reference_samples_large_data_reproducibly(
    server: FakeServer, make_client: MakeClient
) -> None:
    server.script.extend([httpx.Response(200, json={})] * 2)
    client = make_client()
    data = {"a": list(range(100)), "b": [str(i) for i in range(100)]}
    client.upload_reference(data, max_rows=10)
    first = last_json(server)["data"]
    client.upload_reference(data, max_rows=10)
    assert last_json(server)["data"] == first
    assert len(first["a"]) == 10
    assert [str(x) for x in first["a"]] == first["b"]  # rows stay aligned


def test_upload_reference_argument_errors(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()
    with pytest.raises(ValueError, match="same length"):
        client.upload_reference({"a": [1, 2], "b": [1]})
    with pytest.raises(ValueError, match="same length"):
        client.upload_reference({"a": [1, 2]}, predictions=[1])
    with pytest.raises(ValueError, match="not found"):
        client.upload_reference({"a": [1]}, features=["zzz"])
    with pytest.raises(TypeError):
        client.upload_reference(42)
    with pytest.raises(ValueError, match="model_id"):
        make_client(model_id=None).upload_reference({"a": [1]})
    assert server.requests == []


def test_explicit_calls_raise_typed_errors(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client()
    server.script.append(httpx.Response(422, json={"detail": "feature 'a' has 1 usable values"}))
    with pytest.raises(DriftGuardAPIError) as err:
        client.upload_reference({"a": [1.0]})
    assert err.value.status_code == 422 and "usable values" in str(err.value.detail)
    server.script.append(httpx.Response(502, text="<html>bad gateway</html>"))
    with pytest.raises(DriftGuardAPIError) as err2:
        client.get_drift()
    assert err2.value.status_code == 502
    server.script.append(httpx.ConnectError("refused"))
    with pytest.raises(DriftGuardConnectionError):
        client.list_alerts()


# --------------------------------------------------------------- drift / alerts


def test_get_drift_params(server: FakeServer, make_client: MakeClient) -> None:
    from datetime import datetime, timezone

    server.script.append(httpx.Response(200, json={"overall_status": "ok"}))
    out = make_client(model_id="m9").get_drift(
        window_hours=1, as_of=datetime(2026, 1, 1, tzinfo=timezone.utc), persist=False
    )
    assert out == {"overall_status": "ok"}
    req = server.requests[-1]
    assert req.method == "GET" and req.url.path == "/v1/models/m9/drift"
    assert dict(req.url.params) == {
        "window_hours": "1",
        "persist": "false",
        "max_samples": "10000",
        "as_of": "2026-01-01T00:00:00+00:00",
    }


def test_get_overview(server: FakeServer, make_client: MakeClient) -> None:
    server.script.append(httpx.Response(200, json={"total_predictions": 5}))
    assert make_client(model_id="m9").get_overview(window_hours=6) == {"total_predictions": 5}
    req = server.requests[-1]
    assert req.url.path == "/v1/models/m9/overview" and dict(req.url.params) == {
        "window_hours": "6"
    }


def test_alert_calls(server: FakeServer, make_client: MakeClient) -> None:
    client = make_client(model_id="m9")
    server.script.append(httpx.Response(200, json=[{"id": 1}]))
    assert client.list_alerts(state="open") == [{"id": 1}]
    assert dict(server.requests[-1].url.params) == {"state": "open"}
    server.script.append(httpx.Response(200, json={"id": 1, "state": "acknowledged"}))
    assert client.acknowledge_alert(1)["state"] == "acknowledged"
    assert server.requests[-1].method == "POST"
    assert server.requests[-1].url.path == "/v1/alerts/1/acknowledge"


# ------------------------------------------------------------------------- admin


def test_register_model(server: FakeServer) -> None:
    server.script.append(
        httpx.Response(
            201,
            json={
                "id": "mid",
                "name": "credit",
                "version": "1",
                "api_key": "dg_secret",
                "reference_features": ["a", "__prediction__"],
            },
        )
    )
    with DriftGuardAdmin("http://dg.test/", "adm", transport=httpx.MockTransport(server)) as admin:
        model = admin.register_model(
            "credit",
            "1",
            {"a": "numeric", "b": "categorical"},
            reference={"a": [1.0, 2.0], "b": ["x", "y"]},
            predictions=[0.1, 0.2],
            webhook_url="https://hooks.test/x",
        )
    req = server.requests[0]
    assert req.url == "http://dg.test/v1/models" and req.headers["x-admin-key"] == "adm"
    body = json.loads(req.content)
    assert body["feature_schema"] == [
        {"name": "a", "type": "numeric"},
        {"name": "b", "type": "categorical"},
    ]
    assert body["webhook_url"] == "https://hooks.test/x"
    assert body["reference_data"]["__prediction__"] == [0.1, 0.2]
    assert (model.id, model.api_key) == ("mid", "dg_secret")
    assert model.reference_features == ("a", "__prediction__")

    client = model.client(register_atexit=False, transport=httpx.MockTransport(server))
    try:
        assert isinstance(client, DriftGuardClient) and client.model_id == "mid"
        client.log_prediction({"a": 1.0}, 1)
        client.flush(3)
        assert server.requests[-1].headers["x-api-key"] == "dg_secret"
    finally:
        client.close()


def test_register_model_list_schema_minimal_and_errors(server: FakeServer) -> None:
    server.script.extend(
        [
            httpx.Response(201, json={"id": "i", "name": "n", "version": "v", "api_key": "k"}),
            httpx.Response(409, json={"detail": "model 'n' version 'v' exists"}),
            httpx.ConnectError("down"),
        ]
    )
    admin = DriftGuardAdmin("http://dg.test", "adm", transport=httpx.MockTransport(server))
    m = admin.register_model("n", "v", [{"name": "a", "type": "numeric"}])
    assert m.reference_features == ()
    body = json.loads(server.requests[0].content)
    assert "reference_data" not in body and "webhook_url" not in body
    with pytest.raises(DriftGuardAPIError) as err:
        admin.register_model("n", "v", {"a": "numeric"})
    assert err.value.status_code == 409
    with pytest.raises(DriftGuardConnectionError):
        admin.list_models()
    admin.close()


# ------------------------------------------------------------------- converters


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None), (True, True), (3, 3), (1.5, 1.5), ("s", "s"),
        (float("nan"), None), (float("inf"), None), (b"hi", "hi"), ([4], 4), ((), "unsupported"),
    ],
)  # fmt: skip
def test_to_scalar(value: Any, expected: Any) -> None:
    got = to_scalar(value)
    if expected == "unsupported":
        assert type(got).__name__ == "_Unsupported"
    else:
        assert got == expected and type(got) is type(expected)


def test_to_timestamp_edge_cases() -> None:
    assert to_timestamp(None) is None
    assert to_timestamp(True) is None  # bool is not an epoch
    assert to_timestamp(float("nan")) is None
    assert to_timestamp(0) == "1970-01-01T00:00:00+00:00"


def test_columns_to_json_rejects_garbage() -> None:
    assert columns_to_json([{"a": 1}, {"b": 2}]) == {"a": [1, None], "b": [None, 2]}
    with pytest.raises(TypeError):
        columns_to_json("nope")
