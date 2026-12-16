/** Browser-side client for the dashboard's own proxy (/api/proxy/*). No secrets here. */

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public code?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export const PROXY = "/api/proxy";

export function formatDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String(d.msg) : JSON.stringify(d)))
      .join("; ");
  }
  return detail ? JSON.stringify(detail) : "";
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${PROXY}/${path}`, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(0, "Panel sunucusuna ulaşılamıyor", "network");
  }
  const text = await res.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!res.ok) {
    const obj = (body ?? {}) as { detail?: unknown; code?: string };
    throw new ApiError(res.status, formatDetail(obj.detail) || `HTTP ${res.status}`, obj.code);
  }
  return body as T;
}

export const qs = (params: Record<string, string | number | boolean | undefined>): string => {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined) sp.set(k, String(v));
  const s = sp.toString();
  return s ? `?${s}` : "";
};

export const paths = {
  models: () => "v1/models",
  overview: (id: string, windowHours: number) =>
    `v1/models/${id}/overview${qs({ window_hours: windowHours })}`,
  drift: (id: string, windowHours: number, persist = false) =>
    `v1/models/${id}/drift${qs({ window_hours: windowHours, persist })}`,
  history: (id: string, hours = 168) =>
    `v1/models/${id}/drift/history${qs({ hours, limit_per_feature: 500 })}`,
  distribution: (id: string, feature: string, windowHours: number) =>
    `v1/models/${id}/features/${encodeURIComponent(feature)}/distribution${qs({
      window_hours: windowHours,
    })}`,
  alerts: (id: string) => `v1/models/${id}/alerts${qs({ limit: 200 })}`,
  acknowledge: (alertId: number) => `v1/alerts/${alertId}/acknowledge`,
};
