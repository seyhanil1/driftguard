/**
 * Server-only gateway to the DriftGuard API.
 *
 * The browser never sees the admin key: it talks to /api/proxy/*, and this module — which
 * only ever runs inside Next.js Route Handlers — adds `X-Admin-Key` and forwards a small,
 * explicit allowlist of read endpoints (+ alert acknowledgement). Everything else
 * (registering models, ingesting, re-uploading references) is deliberately not reachable
 * through the dashboard.
 */

const DEFAULT_API_URL = "http://127.0.0.1:8000";
const DEV_ADMIN_KEY = "dev-admin-key";
const UPSTREAM_TIMEOUT_MS = 20_000;

export interface BackendConfig {
  apiUrl: string;
  adminKey: string;
  /** Public demo: nothing that writes is forwarded. */
  readOnly?: boolean;
}

export function backendConfig(env: NodeJS.ProcessEnv = process.env): BackendConfig {
  const apiUrl = (env.DRIFTGUARD_API_URL || DEFAULT_API_URL).replace(/\/+$/, "");
  const adminKey =
    env.DRIFTGUARD_ADMIN_KEY || (env.NODE_ENV === "production" ? "" : DEV_ADMIN_KEY);
  const readOnly = /^(1|true|yes)$/i.test(env.DASHBOARD_READ_ONLY ?? "");
  return { apiUrl, adminKey, readOnly };
}

const UUID = "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}";
const FEATURE = "[A-Za-z0-9_.\\-]{1,128}";

interface Route {
  method: "GET" | "POST";
  pattern: RegExp;
  /** Query parameters the dashboard may pass through; everything else is dropped. */
  query: readonly string[];
}

export const ALLOWED_ROUTES: readonly Route[] = [
  { method: "GET", pattern: /^health\/ready$/, query: [] },
  { method: "GET", pattern: /^v1\/models$/, query: [] },
  { method: "GET", pattern: new RegExp(`^v1/models/${UUID}$`), query: [] },
  {
    method: "GET",
    pattern: new RegExp(`^v1/models/${UUID}/overview$`),
    query: ["window_hours"],
  },
  {
    method: "GET",
    pattern: new RegExp(`^v1/models/${UUID}/drift$`),
    query: ["window_hours", "as_of", "persist", "max_samples"],
  },
  {
    method: "GET",
    pattern: new RegExp(`^v1/models/${UUID}/drift/history$`),
    query: ["hours", "feature", "limit_per_feature"],
  },
  {
    method: "GET",
    pattern: new RegExp(`^v1/models/${UUID}/alerts$`),
    query: ["state", "limit", "offset"],
  },
  {
    method: "GET",
    pattern: new RegExp(`^v1/models/${UUID}/features/${FEATURE}/distribution$`),
    query: ["window_hours", "as_of", "max_samples", "max_categories"],
  },
  { method: "POST", pattern: /^v1\/alerts\/\d{1,12}\/acknowledge$/, query: [] },
];

export function matchRoute(method: string, path: string): Route | undefined {
  return ALLOWED_ROUTES.find((r) => r.method === method && r.pattern.test(path));
}

/** Keep only allowlisted query params, each limited to a short, plain value. */
export function filterQuery(source: URLSearchParams, allowed: readonly string[]): string {
  const out = new URLSearchParams();
  for (const key of allowed) {
    const value = source.get(key);
    if (value !== null && value.length <= 64 && /^[\w.:+\-]*$/.test(value)) {
      out.set(key, value);
    }
  }
  const qs = out.toString();
  return qs ? `?${qs}` : "";
}

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

/** POSTs are only accepted from the dashboard's own origin (CSRF guard). */
export function isSameOrigin(request: Request): boolean {
  const origin = request.headers.get("origin");
  if (!origin) return true; // non-browser client (curl, tests): no ambient credentials anyway
  try {
    return new URL(origin).host === request.headers.get("host");
  } catch {
    return false;
  }
}

export async function forward(
  request: Request,
  segments: string[],
  config: BackendConfig = backendConfig(),
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const path = segments.join("/");
  const route = matchRoute(request.method, path);
  if (!route) return json(404, { detail: "Not an allowed dashboard endpoint", code: "not_allowed" });
  if (request.method === "POST" && !isSameOrigin(request)) {
    return json(403, { detail: "Cross-origin request refused", code: "bad_origin" });
  }
  if (config.readOnly && request.method !== "GET") {
    return json(403, { detail: "This is a read-only demo", code: "read_only" });
  }
  if (!config.adminKey) {
    return json(500, {
      detail: "DRIFTGUARD_ADMIN_KEY is not configured on the dashboard server",
      code: "not_configured",
    });
  }

  const params = new URL(request.url).searchParams;
  // GET /drift stores reports and raises alerts unless told otherwise, so it is a write too.
  if (config.readOnly && path.endsWith("/drift")) params.set("persist", "false");
  const search = filterQuery(params, route.query);
  const target = `${config.apiUrl}/${path}${search}`;
  try {
    const upstream = await fetchImpl(target, {
      method: request.method,
      headers: { "X-Admin-Key": config.adminKey, Accept: "application/json" },
      cache: "no-store",
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
    const body = await upstream.text();
    return new Response(body, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
        "cache-control": "no-store",
      },
    });
  } catch (err) {
    const timedOut = err instanceof DOMException && err.name === "TimeoutError";
    return json(502, {
      detail: timedOut
        ? "The DriftGuard API did not answer in time"
        : `Cannot reach the DriftGuard API at ${config.apiUrl}`,
      code: timedOut ? "backend_timeout" : "backend_unreachable",
    });
  }
}
