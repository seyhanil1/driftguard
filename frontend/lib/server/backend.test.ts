import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  backendConfig,
  filterQuery,
  forward,
  isSameOrigin,
  matchRoute,
  type BackendConfig,
} from "./backend.ts";

const ID = "3f2b8c1e-5d4a-4e7b-9c1d-0a1b2c3d4e5f";
const cfg: BackendConfig = { apiUrl: "http://api.test:8000", adminKey: "s3cret-admin" };

interface Call {
  url: string;
  init: RequestInit;
}

function fakeFetch(status = 200, body = '{"ok":true}') {
  const calls: Call[] = [];
  const impl = (async (url: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(url), init: init ?? {} });
    return new Response(body, { status, headers: { "content-type": "application/json" } });
  }) as typeof fetch;
  return { calls, impl };
}

const req = (path: string, init?: RequestInit) => new Request(`http://dash.test/api/proxy/${path}`, init);

describe("allowlist", () => {
  it("accepts the dashboard's read endpoints and acknowledge", () => {
    for (const p of [
      "v1/models",
      `v1/models/${ID}`,
      `v1/models/${ID}/overview`,
      `v1/models/${ID}/drift`,
      `v1/models/${ID}/drift/history`,
      `v1/models/${ID}/alerts`,
      `v1/models/${ID}/features/__prediction__/distribution`,
      `v1/models/${ID}/features/income/distribution`,
      "health/ready",
    ]) {
      assert.ok(matchRoute("GET", p), p);
    }
    assert.ok(matchRoute("POST", "v1/alerts/42/acknowledge"));
  });

  it("refuses everything else — admin-only writes stay unreachable from the browser", () => {
    for (const [m, p] of [
      ["POST", "v1/models"],
      ["POST", "v1/ingest"],
      ["POST", `v1/models/${ID}/reference`],
      ["GET", "openapi.json"],
      ["GET", `v1/models/${ID}/../../admin`],
      ["GET", `v1/models/not-a-uuid/overview`],
      ["GET", `v1/models/${ID}/features/a/b/distribution`],
      ["GET", `v1/models/${ID}/features/${"x".repeat(129)}/distribution`],
      ["POST", "v1/alerts/abc/acknowledge"],
      ["GET", "v1/alerts/42/acknowledge"],
      ["POST", `v1/models/${ID}/overview`],
      ["DELETE", `v1/models/${ID}`],
    ] as const) {
      assert.equal(matchRoute(m, p), undefined, `${m} ${p}`);
    }
  });
});

describe("query filtering", () => {
  it("passes only allowlisted, plain-valued params", () => {
    const sp = new URLSearchParams("window_hours=24&evil=1&persist=true&as_of=2026-01-01T00:00:00");
    assert.equal(filterQuery(sp, ["window_hours", "persist"]), "?window_hours=24&persist=true");
    assert.equal(filterQuery(new URLSearchParams("window_hours=1%26x%3D2"), ["window_hours"]), "");
    assert.equal(filterQuery(new URLSearchParams("a=" + "9".repeat(65)), ["a"]), "");
    assert.equal(filterQuery(new URLSearchParams(""), ["a"]), "");
  });
});

describe("forward", () => {
  it("adds the admin key server-side and never echoes it back", async () => {
    const { calls, impl } = fakeFetch(200, '{"total_predictions":5}');
    const res = await forward(req(`v1/models/${ID}/overview?window_hours=6&junk=1`), ["v1", "models", ID, "overview"], cfg, impl);
    assert.equal(res.status, 200);
    assert.equal(await res.text(), '{"total_predictions":5}');
    assert.equal(calls[0].url, `http://api.test:8000/v1/models/${ID}/overview?window_hours=6`);
    assert.equal((calls[0].init.headers as Record<string, string>)["X-Admin-Key"], "s3cret-admin");
    assert.equal(res.headers.get("cache-control"), "no-store");
    assert.ok(![...res.headers.values()].some((v) => v.includes("s3cret-admin")));
  });

  it("relays upstream errors (status + body) unchanged", async () => {
    const { impl } = fakeFetch(404, '{"detail":"model not found"}');
    const res = await forward(req(`v1/models/${ID}`), ["v1", "models", ID], cfg, impl);
    assert.equal(res.status, 404);
    assert.deepEqual(await res.json(), { detail: "model not found" });
  });

  it("answers 404 for non-allowlisted paths without contacting the backend", async () => {
    const { calls, impl } = fakeFetch();
    const res = await forward(req("v1/ingest", { method: "POST" }), ["v1", "ingest"], cfg, impl);
    assert.equal(res.status, 404);
    assert.equal(calls.length, 0);
  });

  it("maps a down backend to 502 backend_unreachable", async () => {
    const boom = (async () => {
      throw new TypeError("fetch failed");
    }) as typeof fetch;
    const res = await forward(req("v1/models"), ["v1", "models"], cfg, boom);
    assert.equal(res.status, 502);
    const body = (await res.json()) as { code: string; detail: string };
    assert.equal(body.code, "backend_unreachable");
    assert.ok(body.detail.includes("http://api.test:8000"));
    assert.ok(!body.detail.includes("s3cret-admin"));
  });

  it("refuses to run without an admin key", async () => {
    const { calls, impl } = fakeFetch();
    const res = await forward(req("v1/models"), ["v1", "models"], { ...cfg, adminKey: "" }, impl);
    assert.equal(res.status, 500);
    assert.equal(((await res.json()) as { code: string }).code, "not_configured");
    assert.equal(calls.length, 0);
  });

  it("blocks cross-origin acknowledge (CSRF) but allows same-origin and header-less clients", async () => {
    const { calls, impl } = fakeFetch(200, "{}");
    const path = ["v1", "alerts", "7", "acknowledge"];
    const evil = new Request("http://dash.test/api/proxy/v1/alerts/7/acknowledge", {
      method: "POST",
      headers: { origin: "http://evil.example", host: "dash.test" },
    });
    assert.equal((await forward(evil, path, cfg, impl)).status, 403);
    assert.equal(calls.length, 0);

    const same = new Request("http://dash.test/api/proxy/v1/alerts/7/acknowledge", {
      method: "POST",
      headers: { origin: "http://dash.test", host: "dash.test" },
    });
    assert.equal((await forward(same, path, cfg, impl)).status, 200);
    assert.equal(calls.length, 1);
    assert.equal(isSameOrigin(new Request("http://x/", { method: "POST" })), true);
    assert.equal(isSameOrigin(new Request("http://x/", { headers: { origin: "not a url", host: "x" } })), false);
  });
});

describe("read-only demo", () => {
  const demo: BackendConfig = { ...cfg, readOnly: true };

  it("refuses writes without contacting the API", async () => {
    const { calls, impl } = fakeFetch();
    const path = "v1/alerts/42/acknowledge";
    const res = await forward(req(path, { method: "POST" }), path.split("/"), demo, impl);
    assert.equal(res.status, 403);
    assert.equal(((await res.json()) as { code: string }).code, "read_only");
    assert.equal(calls.length, 0);
  });

  it("forces persist=false on drift evaluation, whatever the browser asks for", async () => {
    const { calls, impl } = fakeFetch();
    const path = `v1/models/${ID}/drift`;
    for (const query of ["", "?persist=true", "?persist=true&persist=true"]) {
      await forward(req(`${path}${query}`), path.split("/"), demo, impl);
    }
    assert.deepEqual(
      calls.map((c) => new URL(c.url).searchParams.getAll("persist")),
      [["false"], ["false"], ["false"]],
    );
  });

  it("is switched on by DASHBOARD_READ_ONLY", () => {
    const env = { DASHBOARD_READ_ONLY: "true" } as unknown as NodeJS.ProcessEnv;
    assert.equal(backendConfig(env).readOnly, true);
  });
});

describe("config", () => {
  it("defaults to local dev; requires an explicit key in production", () => {
    assert.deepEqual(backendConfig({ NODE_ENV: "development" } as NodeJS.ProcessEnv), {
      apiUrl: "http://127.0.0.1:8000",
      adminKey: "dev-admin-key",
      readOnly: false,
    });
    assert.equal(backendConfig({ NODE_ENV: "production" } as NodeJS.ProcessEnv).adminKey, "");
    assert.deepEqual(
      backendConfig({ DRIFTGUARD_API_URL: "http://api:8000///", DRIFTGUARD_ADMIN_KEY: "k" } as unknown as NodeJS.ProcessEnv),
      { apiUrl: "http://api:8000", adminKey: "k", readOnly: false },
    );
  });
});
