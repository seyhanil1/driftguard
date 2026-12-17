# DriftGuard

**End-to-end ML observability: detect data drift, prediction drift and data-quality issues in production models — with a Python SDK, a live traffic simulator, alerts with signed webhooks, and a real-time Next.js dashboard.**

![DriftGuard dashboard](docs/dashboard.png)

| | |
|---|---|
| **Backend** | FastAPI · Pydantic v2 · async SQLAlchemy 2 · SQLite (local) / PostgreSQL · optional Redis |
| **Drift engine** | pure NumPy / SciPy — PSI, KS, Wasserstein, χ², missing & out-of-range tracking |
| **SDK** | `pip install -e ./sdk` — non-blocking batching client, `@track_prediction`, retries, never crashes your model |
| **Simulator** | fintech credit-risk traffic: baseline → gradual drift → sudden categorical shift → data-quality burst |
| **Dashboard** | Next.js (App Router) · TypeScript · Tailwind · Recharts, dark-mode first, admin key stays server-side |
| **CI** | GitHub Actions: pytest · mypy (strict) · ruff · eslint · tsc · build · an end-to-end job |

## Architecture

```mermaid
flowchart LR
    subgraph Producer["Your model service"]
        M[Model] --> SDK["driftguard SDK<br/>queue · batching · retry"]
    end
    SIM["Simulator<br/>4 drift scenarios"] --> SDK
    SDK -- "POST /v1/ingest<br/>X-API-Key" --> API

    subgraph Backend["FastAPI backend"]
        API[REST API] --> ENG["Drift engine<br/>PSI · KS · Wasserstein · χ²<br/>missing / out-of-range"]
        SCH["Scheduler<br/>(optional)"] --> ENG
        ENG --> AL["Alerts<br/>1 open alert / model+feature"]
        AL -- "HMAC-signed JSON" --> WH[(Webhook)]
        API <--> DB[("SQLite / PostgreSQL")]
        API <-.-> RC[("Redis<br/>or in-memory")]
    end

    subgraph Dash["Next.js dashboard"]
        UI["React UI<br/>(browser)"] -- "/api/proxy/*" --> PX["Route Handler<br/>allowlist · CSRF check<br/>adds X-Admin-Key"]
    end
    PX -- "X-Admin-Key" --> API
```

The browser never talks to the API directly and never sees the admin key: the dashboard's Route Handler forwards an explicit allowlist of read endpoints (plus alert acknowledgement) and refuses everything else.

## Quick start — no Docker, no Redis

SQLite and an in-memory cache are the defaults, so nothing besides Python and Node is needed. Three terminals (Windows PowerShell shown; use `source .venv/bin/activate` on macOS/Linux):

```powershell
# 1) API  — http://127.0.0.1:8000  (docs at /docs)
cd backend
py -m venv .venv ; .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e ../sdk numpy            # SDK + what the simulator needs
uvicorn app.main:app --port 8000
```

```powershell
# 2) Live traffic — from the repo root, same venv
python -m simulator.run --api-url http://127.0.0.1:8000 --speed fast
```

```powershell
# 3) Dashboard — http://localhost:3000
cd frontend
npm ci
npm run dev
```

Open <http://localhost:3000>, pick the model, and switch **Canlı İzleme** (live, 5 s) on. With nothing registered yet the dashboard shows a short guide instead of an empty page.

Simulator flags: `--speed fast|normal|slow`, `--scenarios gradual,sudden`, `--ticks`, `--rows`, `--seed`, `--webhook-url`, `--admin-key` (default `$DRIFTGUARD_ADMIN_KEY` / `dev-admin-key`), and `--verify` (exit code 1 if an expected detection is missing — used by CI).

## Public demo (one free container)

[`deploy/demo/`](deploy/demo) packs the dashboard and the API into one image for a public,
**read-only** portfolio demo:

- only the dashboard is exposed; the API listens on localhost inside the container, with an admin
  key generated at start-up;
- `DASHBOARD_READ_ONLY=true` refuses acknowledgements and forces `persist=false`;
- the data is produced by the simulator (with `--verify`) while the image is built, and its
  timestamps are moved up to "now" at start-up.

To deploy on [Render](https://render.com): **New → Blueprint**, pick this repository, **Apply**
([`render.yaml`](render.yaml)). A free instance sleeps when idle, so the first visit after a
pause takes a while.

## Docker Compose

```bash
docker compose up --build        # postgres + redis + api (:8000) + dashboard (:3000)
python -m simulator.run --api-url http://localhost:8000 --speed normal   # from the host
docker compose down -v           # stop and drop the database volume
```

Copy `.env.example` to `.env` to change ports, keys or thresholds. `DRIFT_EVAL_INTERVAL_SECONDS` (60 in compose) makes the API re-evaluate every model periodically so alerts update without anyone pressing a button.

> The compose stack and the Dockerfiles have **not been run on the author's machine** (no Docker installed there). The same code paths are exercised without containers by the `e2e` CI job and by the local run above; the PostgreSQL DDL was compiled, not executed.

## What the dashboard shows

| Panel | Source endpoint |
|---|---|
| Model picker, time window, **Drift Hesapla** (persisting evaluation), **Canlı İzleme** (5 s auto-refresh) | `GET /v1/models`, `GET …/drift?persist=true` |
| KPI cards — total predictions, avg / p95 latency, overall drift status, active alerts | `GET …/overview` |
| Drift time series per feature (PSI or KS) with the 0.10 / 0.25 threshold lines | `GET …/drift/history` |
| Feature health table — PSI, KS / χ² p, Wasserstein, missing %, out-of-range %, status; click a row to focus | `GET …/drift` |
| Reference vs. current distribution (bins or categories, unseen categories flagged) | `GET …/features/{name}/distribution` |
| Alert feed — open / acknowledged / resolved, webhook delivery badge, one-click **Onayla (Acknowledge)** | `GET …/alerts`, `POST /v1/alerts/{id}/acknowledge` |

Live mode polls with `persist=false`, so watching the dashboard never fills the database with reports; use **Drift Hesapla** or the server-side scheduler to record evaluations (and raise alerts).

## SDK

```python
from driftguard import DriftGuardAdmin

admin = DriftGuardAdmin("http://127.0.0.1:8000", admin_key="dev-admin-key")
model = admin.register_model(
    "credit-risk", "1.0",
    {"income": "numeric", "employment_type": "categorical"},
    reference=train_df, predictions=train_scores,   # baseline + prediction drift
)
client = model.client()          # keep model.api_key: the server shows it only once

@client.track_prediction          # logs features, prediction and measured latency_ms
def score(row: dict) -> float: ...
```

`log_prediction` never blocks and never raises: a daemon thread batches by size / interval, retries with exponential backoff and jitter (honouring `Retry-After`), flushes on `atexit`, and drops — counted in `client.stats` — when the server stays unreachable. More in [`sdk/README.md`](sdk/README.md).

## Statistical methodology

Every feature (and the model output, stored as the reserved feature `__prediction__`) is compared against a **reference** distribution captured at registration time with the **current window** of logged predictions.

| Signal | Applies to | How it is used |
|---|---|---|
| **PSI** — `Σ (aᵢ − eᵢ)·ln(aᵢ / eᵢ)` | numeric (equal-frequency reference bins, default 10) and categorical | The effect-size measure that **decides the status**: ≥ 0.25 → `DRIFT`, ≥ 0.10 → `WARNING`. |
| **KS two-sample** | numeric | Statistic and p-value are reported; a significant p-value (α = 0.01) alone can only raise `WARNING`. |
| **Wasserstein-1** | numeric | Shift in the feature's own units — informative, not thresholded. |
| **χ² homogeneity** (2 × K table) | categorical | p-value reported; categories unseen in the reference are counted and flagged. |
| **Missing rate** | all | One-sided binomial test of the current rate against the reference rate. |
| **Out-of-range rate** | numeric | Share of values outside the reference `[min, max]`, tested against the expected `2/(n+1)`. |

Design decisions, and why:

- **PSI smoothing.** Bin proportions get an add-½ (Jeffreys) pseudo-count, so empty bins and categories that exist on only one side never produce `ln(0)` or infinities.
- **Small-window noise floor.** PSI is biased upward when the current window is small — a 50-row window of *unchanged* data routinely exceeds 0.10. Each PSI threshold is therefore `max(threshold, χ²₍ₖ₋₁₎(1−α) · (1/n_ref + 1/n_cur))`, the PSI that sampling noise alone would reach. Large windows are unaffected (the floor drops below 0.10 / 0.25); the reported PSI is always the raw value. A simulation of repeated no-drift windows showed the unadjusted rule alarming ~7 % of the time at n = 50.
- **p-values don't decide `DRIFT`.** With enough rows, practically irrelevant shifts become "significant", so a p-value alone only escalates to `WARNING`; PSI (an effect size) is what triggers `DRIFT`.
- **Data quality is separate.** PSI barely moves when 25 % of a feature turns `null` or when a unit bug multiplies a column by 1000. Missing and out-of-range rates therefore have their own tests, with severity from the size of the increase (`QUALITY_RATE_WARNING` 5 %, `QUALITY_RATE_DRIFT` 20 %); the feature's status is the worst of all signals.
- **Edge cases.** Constant features get a 3-bin layout, undefined statistics are `null` (never `inf`/exceptions), and windows below `MIN_CURRENT_SAMPLES` (30) report `insufficient_data` rather than a verdict.
- **Reference storage.** Bin edges + counts (or category counts) and a ≤ 1000-point quantile-compressed sample for KS / Wasserstein, so the database never keeps the training set.

### Alerts

One unresolved alert exists per (model, feature). Repeats of the same-or-higher severity bump `occurrences`; an escalation `warning → drift` resolves the old alert and opens a new one; an `ok` evaluation resolves it; `insufficient_data` leaves it untouched. New alerts are POSTed as JSON to the model's `webhook_url` (or `ALERT_WEBHOOK_URL`) with retries and a delivery status stored on the alert; with `WEBHOOK_SIGNING_SECRET` the body is signed (`X-DriftGuard-Signature: sha256=<hmac>`). In production, private/loopback webhook targets are refused (SSRF guard).

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/models` | `X-Admin-Key` | Register a model (+ optional `reference_data`, `webhook_url`). Returns `api_key` **once**. |
| `GET /v1/models`, `GET /v1/models/{id}` | admin, or the model's `X-API-Key` (get only) | Read |
| `POST /v1/models/{id}/reference` | admin / model key | (Re)define reference distributions |
| `POST /v1/ingest` | `X-API-Key` | Batch of `{features, prediction, actual_label?, latency_ms?, timestamp?}` (atomic, ≤ 1000) |
| `GET /v1/models/{id}/drift?window_hours=&as_of=&persist=` | admin / model key | Per-feature statistics + overall status; creates / updates / resolves alerts when persisted |
| `GET /v1/models/{id}/alerts?state=` · `POST /v1/alerts/{id}/acknowledge` | admin / model key | Alerts with webhook status; idempotent acknowledge |
| `GET /v1/models/{id}/overview` · `/drift/history` · `/features/{name}/distribution` | admin / model key | Dashboard data |
| `GET /health`, `/health/live`, `/health/ready` | – | Liveness / readiness (DB, and Redis if configured) |

`as_of` (UTC; future values → 422) evaluates the window ending at that instant — the simulator uses it to replay a virtual hour-by-hour timeline. API keys are stored only as SHA-256 digests.

## Configuration

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./driftguard.db` | `postgresql+asyncpg://…` in production |
| `REDIS_URL` | *(unset → in-memory cache)* | |
| `ADMIN_API_KEY` | `dev-admin-key` | production requires a non-default key ≥ 16 chars and a non-SQLite database |
| `CORS_ALLOW_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | only for browsers calling the API directly; `*` is rejected in production |
| `PSI_WARNING_THRESHOLD` / `PSI_DRIFT_THRESHOLD` | `0.1` / `0.25` | |
| `SIGNIFICANCE_LEVEL`, `MIN_CURRENT_SAMPLES` | `0.01`, `30` | |
| `QUALITY_RATE_WARNING` / `QUALITY_RATE_DRIFT` | `0.05` / `0.20` | missing / out-of-range severity |
| `DRIFT_EVAL_INTERVAL_SECONDS` | `0` (off) | background evaluation of every model |
| `ALERT_WEBHOOK_URL`, `WEBHOOK_SIGNING_SECRET` | *(empty)* | |
| `DRIFTGUARD_API_URL`, `DRIFTGUARD_ADMIN_KEY` | `http://127.0.0.1:8000`, `dev-admin-key` | **dashboard server only** — see [`frontend/.env.example`](frontend/.env.example); the key is mandatory when `NODE_ENV=production` |

The full list is in [`.env.example`](.env.example).

## Development

```powershell
cd backend   ; pytest --cov=app ; mypy ; ruff check . ; ruff format --check .   # in-memory SQLite
cd sdk       ; pytest ; mypy ; ruff check .                                       # httpx.MockTransport
cd simulator ; pytest ; mypy . ; ruff check .
cd frontend  ; npm run lint ; npm run typecheck ; npm test ; npm run build
```

CI (`.github/workflows/ci.yml`) runs all of the above on every push / PR, plus an `e2e` job that boots the API and the built dashboard, streams the simulator with `--verify`, and checks that the dashboard proxy serves data, refuses non-allowlisted endpoints and leaks no admin key.

```
backend/    FastAPI app, drift engine (app/engine/drift.py), alerts, dashboard endpoints, tests
sdk/        driftguard package (client, admin helper, value conversion) + tests
simulator/  credit-risk generator, four scenarios, CLI (python -m simulator.run) + tests
frontend/   Next.js dashboard; app/api/proxy = server-side gateway (lib/server/backend.ts)
docker-compose.yml · .env.example · .github/workflows/ci.yml
```

## Limitations

- Tables are created on startup (`DB_AUTO_CREATE`); Alembic migrations are not set up yet.
- The scheduler runs inside the API process, so it assumes a single API instance.
- The dashboard has no user login of its own: anyone who can reach it can read all models and acknowledge alerts. Run it on localhost or behind your own authenticating reverse proxy.
- Labels (`actual_label`) are stored but not yet used for performance-drift metrics.
