# Public read-only demo in one container: dashboard on $PORT, API on localhost only, with
# simulated data baked in. Build from the repository root:
#   docker build -f deploy/demo/Dockerfile -t driftguard-demo .
FROM node:24-bookworm-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN NEXT_TELEMETRY_DISABLED=1 NEXT_OUTPUT=standalone npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

COPY --from=web /usr/local/bin/node /usr/local/bin/node
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY sdk ./sdk
RUN pip install ./sdk

COPY backend/app ./backend/app
COPY simulator ./simulator
COPY deploy/demo ./deploy/demo
RUN python -m compileall -q backend simulator deploy \
    && python deploy/demo/seed.py /srv/seed/demo.db

COPY --from=web /web/.next/standalone ./web
COPY --from=web /web/.next/static ./web/.next/static

RUN useradd --create-home --uid 10001 appuser
USER appuser
ENV PORT=10000 DEMO_SEED_DB=/srv/seed/demo.db
EXPOSE 10000
CMD ["python", "deploy/demo/serve.py"]
