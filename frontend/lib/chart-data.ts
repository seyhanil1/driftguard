import { fmtEdge, fmtNum } from "./format.ts";
import type { CategoryBin, DistributionResponse, HistoryResponse, NumericBin } from "./types.ts";

export type Metric = "psi" | "ks";

export interface TimeRow {
  t: number;
  /** series values keyed `s0`, `s1`, … (feature names may contain dots, which Recharts parses) */
  [key: string]: number | null;
}

export interface TimeSeries {
  rows: TimeRow[];
  /** features that have at least one value for this metric, in `order` */
  features: string[];
  max: number;
}

/** Merge per-feature histories into one row per evaluation window (by window_end). */
export function buildTimeSeries(
  history: HistoryResponse | undefined,
  metric: Metric,
  order: string[],
): TimeSeries {
  const rank = new Map(order.map((f, i) => [f, i]));
  const series = (history?.series ?? [])
    .map((s) => ({
      name: s.feature_name,
      points: s.points
        .map((p) => ({
          t: Date.parse(p.window_end),
          v: metric === "psi" ? p.psi_score : p.ks_stat,
        }))
        .filter((p) => Number.isFinite(p.t)),
    }))
    .filter((s) => s.points.some((p) => p.v !== null && Number.isFinite(p.v)))
    .sort(
      (a, b) =>
        (rank.get(a.name) ?? Number.MAX_SAFE_INTEGER) - (rank.get(b.name) ?? Number.MAX_SAFE_INTEGER) ||
        a.name.localeCompare(b.name),
    );

  const byTime = new Map<number, TimeRow>();
  let max = 0;
  series.forEach((s, i) => {
    for (const { t, v } of s.points) {
      const row = byTime.get(t) ?? { t };
      row[`s${i}`] = v !== null && Number.isFinite(v) ? v : null;
      if (typeof row[`s${i}`] === "number") max = Math.max(max, row[`s${i}`] as number);
      byTime.set(t, row);
    }
  });
  return {
    rows: [...byTime.values()].sort((a, b) => a.t - b.t),
    features: series.map((s) => s.name),
    max,
  };
}

/** Y-axis upper bound that always keeps the 0.25 threshold line in view for PSI. */
export function yMax(metric: Metric, dataMax: number): number {
  if (metric === "ks") return 1;
  return Math.max(0.3, Math.ceil(dataMax * 1.1 * 10) / 10);
}

export type YScale = "sqrt" | "linear";

/**
 * Tick positions for the drift chart. PSI can jump from 0.05 to 3 when a category appears,
 * which flattens the 0.10 / 0.25 thresholds on a linear axis; the square-root scale keeps
 * them readable, so its ticks are explicit (always including both thresholds).
 */
export function yTicks(metric: Metric, scale: YScale, max: number): number[] | undefined {
  if (metric === "ks" || scale === "linear") return undefined;
  const candidates = [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10];
  const top = yMax(metric, max);
  return candidates.filter((t) => t <= top);
}

export interface DistRow {
  label: string;
  reference: number;
  current: number | null;
  referenceCount: number;
  currentCount: number;
  unseen: boolean;
  range?: string;
}

export function buildDistribution(
  dist: DistributionResponse | undefined,
  mode: "fraction" | "count",
): DistRow[] {
  if (!dist) return [];
  const val = (frac: number | null, count: number) =>
    mode === "fraction" ? (frac === null ? null : frac * 100) : count;
  if (dist.bins) {
    return dist.bins.map((b: NumericBin) => ({
      label: `${fmtEdge(b.lower)}–${fmtEdge(b.upper)}`,
      range: `${fmtNum(b.lower, 2)} – ${fmtNum(b.upper, 2)}`,
      reference: val(b.reference_fraction, b.reference_count) ?? 0,
      current: val(b.current_fraction, b.current_count),
      referenceCount: b.reference_count,
      currentCount: b.current_count,
      unseen: false,
    }));
  }
  return (dist.categories ?? []).map((c: CategoryBin) => ({
    label: c.category,
    reference: val(c.reference_fraction, c.reference_count) ?? 0,
    current: val(c.current_fraction, c.current_count),
    referenceCount: c.reference_count,
    currentCount: c.current_count,
    unseen: c.unseen_in_reference,
  }));
}
