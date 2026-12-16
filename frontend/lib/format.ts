import type { DriftStatus } from "./types";

const dash = "—";

export function fmtInt(n: number | null | undefined): string {
  return n === null || n === undefined ? dash : n.toLocaleString("tr-TR");
}

export function fmtNum(n: number | null | undefined, digits = 3): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return dash;
  return n.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Wasserstein is in the feature's own units: compact when large, 3 decimals when small. */
export function fmtMetric(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return dash;
  return Math.abs(n) >= 1000 ? fmtEdge(n) : fmtNum(n, Math.abs(n) >= 10 ? 1 : 3);
}

export function fmtMs(n: number | null | undefined): string {
  return n === null || n === undefined ? dash : n.toLocaleString("tr-TR", { maximumFractionDigits: 1 });
}

export function fmtPct(rate: number | null | undefined, digits = 1): string {
  if (rate === null || rate === undefined || !Number.isFinite(rate)) return dash;
  return `%${(rate * 100).toLocaleString("tr-TR", { maximumFractionDigits: digits })}`;
}

/** p-values span many orders of magnitude: scientific below 0.001. */
export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return dash;
  if (p === 0) return "<1e-300";
  if (p < 0.001) return p.toExponential(1).replace("e-", "e−");
  return p.toLocaleString("tr-TR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
}

/** Compact bin-edge formatting: 52 000 → "52k", 0.2831 → "0,28". */
export function fmtEdge(n: number): string {
  const a = Math.abs(n);
  if (a >= 1e6) return `${(n / 1e6).toLocaleString("tr-TR", { maximumFractionDigits: 1 })}M`;
  if (a >= 1e4) return `${(n / 1e3).toLocaleString("tr-TR", { maximumFractionDigits: 0 })}k`;
  if (a >= 100) return n.toLocaleString("tr-TR", { maximumFractionDigits: 0 });
  if (a >= 1) return n.toLocaleString("tr-TR", { maximumFractionDigits: 1 });
  return n.toLocaleString("tr-TR", { maximumFractionDigits: 2 });
}

export function timeAgo(iso: string | number | null | undefined, now = Date.now()): string {
  if (iso === null || iso === undefined) return dash;
  const t = typeof iso === "number" ? iso : Date.parse(iso);
  if (!Number.isFinite(t)) return dash;
  const s = Math.max(0, Math.round((now - t) / 1000));
  if (s < 5) return "az önce";
  if (s < 60) return `${s} sn önce`;
  if (s < 3600) return `${Math.floor(s / 60)} dk önce`;
  if (s < 86400) return `${Math.floor(s / 3600)} sa önce`;
  return `${Math.floor(s / 86400)} gün önce`;
}

export function fmtClock(ms: number): string {
  return new Date(ms).toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" });
}

export function fmtDateTime(ms: number): string {
  return new Date(ms).toLocaleString("tr-TR", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function featureLabel(name: string): string {
  return name === "__prediction__" ? "prediction" : name;
}

export const STATUS_RANK: Record<DriftStatus, number> = {
  drift: 3,
  warning: 2,
  ok: 1,
  insufficient_data: 0,
};
