"""Shared by the demo's build-time seeding and its runtime supervisor."""

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))  # for scripts that import the app (shift.py)


def start_api(db_path: Path, admin_key: str, port: int) -> subprocess.Popen[bytes]:
    """The API, reachable only from inside this machine / container."""
    env = {
        **os.environ,
        "ADMIN_API_KEY": admin_key,
        "DATABASE_URL": f"sqlite+aiosqlite:///{db_path.as_posix()}",
        "ENVIRONMENT": "development",
        "REDIS_URL": "",
        "PYTHONPATH": str(BACKEND),
    }
    command = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1"]
    command += ["--port", str(port), "--no-access-log"]
    return subprocess.Popen(command, cwd=BACKEND, env=env)


def wait_for_api(api: subprocess.Popen[bytes], port: int, timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if api.poll() is not None:
            raise RuntimeError(f"the API exited with code {api.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health/live", timeout=2).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    raise RuntimeError("the API did not become ready in time")


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
