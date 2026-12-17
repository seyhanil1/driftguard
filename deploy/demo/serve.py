"""Run the public read-only demo: the API on localhost and the dashboard on $PORT.

Only the dashboard is exposed. Its admin key is random, generated here and never leaves the
machine; DASHBOARD_READ_ONLY stops visitors from changing anything.
"""

import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, start_api, stop, wait_for_api
from shift import shift_timestamps

API_PORT = int(os.environ.get("DEMO_API_PORT", "8000"))
SEED_DB = Path(os.environ.get("DEMO_SEED_DB", ROOT / "seed" / "demo.db"))
RUN_DB = Path(os.environ.get("DEMO_DB", "/tmp/driftguard-demo.db"))
WEB_DIR = Path(os.environ.get("DEMO_WEB_DIR", ROOT / "web"))
REFRESH_SECONDS = 600


def main() -> int:
    stopping = False

    def request_stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    shutil.copyfile(SEED_DB, RUN_DB)
    shift_timestamps(RUN_DB)
    admin_key = secrets.token_urlsafe(32)
    api = start_api(RUN_DB, admin_key, API_PORT)
    web = None
    try:
        # Open the public port only once the API answers, so no visitor sees a half-started demo.
        wait_for_api(api, API_PORT)
        env = {
            **os.environ,
            "NODE_ENV": "production",
            "HOSTNAME": "0.0.0.0",
            "PORT": os.environ.get("PORT", "10000"),
            "DRIFTGUARD_API_URL": f"http://127.0.0.1:{API_PORT}",
            "DRIFTGUARD_ADMIN_KEY": admin_key,
            "DASHBOARD_READ_ONLY": "true",
        }
        web = subprocess.Popen(["node", "server.js"], cwd=WEB_DIR, env=env)
        refreshed = time.monotonic()
        while not stopping:
            if api.poll() is not None or web.poll() is not None:
                print("a demo process exited unexpectedly", file=sys.stderr)
                return 1
            if time.monotonic() - refreshed > REFRESH_SECONDS:
                shift_timestamps(RUN_DB)
                refreshed = time.monotonic()
            time.sleep(1)
        return 0
    finally:
        if web is not None:
            stop(web)
        stop(api)


if __name__ == "__main__":
    raise SystemExit(main())
