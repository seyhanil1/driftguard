"""Build the demo database by running the real simulator against the real API.

    python deploy/demo/seed.py OUTPUT.db

Runs at image build time. ``--verify`` is on, so the build fails if drift detection does not
see what the simulated scenarios cause. Alert webhooks go to a throwaway local receiver.
"""

import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import ROOT, start_api, stop, wait_for_api

API_PORT = 18000


class _Receiver(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.send_response(204)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


def main(target: Path) -> None:
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)

    receiver = ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    threading.Thread(target=receiver.serve_forever, daemon=True).start()
    admin_key = secrets.token_urlsafe(32)
    api = start_api(target, admin_key, API_PORT)
    try:
        wait_for_api(api, API_PORT)
        command = [sys.executable, "-m", "simulator.run", "--speed", "normal", "--verify"]
        command += ["--api-url", f"http://127.0.0.1:{API_PORT}"]
        command += ["--webhook-url", f"http://127.0.0.1:{receiver.server_port}/demo-hook"]
        env = {**os.environ, "DRIFTGUARD_ADMIN_KEY": admin_key}
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        time.sleep(3)  # webhooks are delivered after the responses; let the last ones finish
    finally:
        stop(api)
        receiver.shutdown()
    print(f"demo database written to {target} ({target.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
