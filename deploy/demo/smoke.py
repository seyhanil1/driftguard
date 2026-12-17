"""Check a running demo from the outside, like a visitor would.

python deploy/demo/smoke.py http://127.0.0.1:10000
"""

import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def call(base: str, path: str, method: str = "GET") -> tuple[int, str]:
    request = urllib.request.Request(base + path, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def get_json(base: str, path: str) -> Any:
    status, body = call(base, path)
    assert status == 200, f"{path} -> {status} {body[:200]}"
    return json.loads(body)


def wait_until_ready(base: str, timeout: float = 600) -> None:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        try:
            if call(base, "/api/proxy/health/ready")[0] == 200:
                print(f"ready after {time.monotonic() - started:.0f} s")
                return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    raise AssertionError("the demo did not become ready")


def history_points(base: str, model: str) -> int:
    history = get_json(base, f"/api/proxy/v1/models/{model}/drift/history?hours=168")
    return sum(len(series["points"]) for series in history["series"])


def main(base: str) -> None:
    wait_until_ready(base)

    status, page = call(base, "/")
    assert status == 200 and "Canlı demo" in page, "page lacks the demo notice"  # noqa: RUF001

    models = get_json(base, "/api/proxy/v1/models")
    assert models, "no model in the demo"
    model = models[0]["id"]
    before = history_points(base, model)
    assert before > 0, "drift history is empty"

    drift = get_json(base, f"/api/proxy/v1/models/{model}/drift?window_hours=24&persist=true")
    assert drift["overall_status"] != "insufficient_data", "the last 24 h are empty"
    assert history_points(base, model) == before, "a visitor was able to store a drift report"

    alerts = get_json(base, f"/api/proxy/v1/models/{model}/alerts?state=open")
    assert alerts, "no open alerts to show"
    status, body = call(base, f"/api/proxy/v1/alerts/{alerts[0]['id']}/acknowledge", "POST")
    assert status == 403 and "read_only" in body, f"acknowledge was not refused: {status} {body}"
    status, _ = call(base, "/api/proxy/v1/ingest", "POST")
    assert status in (403, 404), f"ingest is reachable: {status}"

    print(
        f"demo OK: {before} history points, {len(alerts)} open alerts, "
        f"24 h status {drift['overall_status']}"
    )


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
