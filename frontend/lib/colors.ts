import type { DriftStatus } from "./types";

/**
 * Categorical series colors, dark mode, fixed order (never cycled).
 * Validated against the #191919 chart surface: lightness band, chroma floor, adjacent-pair
 * CVD ΔE >= 10, normal-vision ΔE >= 21, contrast >= 3:1.
 */
export const SERIES = [
  "#338ced", // blue
  "#e76624", // orange
  "#00a888", // aqua
  "#d28e05", // yellow
  "#e24d8b", // magenta
  "#0aac23", // green
  "#9887ef", // violet
  "#eb6263", // red
] as const;

export const OVERFLOW_SERIES = "#9c9c9c";

/** Reserved status colors — never used for series. Always paired with an icon + label. */
export const STATUS_COLOR = {
  ok: "#0aac23",
  warning: "#fbb315",
  drift: "#dc3c3d",
  insufficient_data: "#9c9c9c",
} as const satisfies Record<DriftStatus, string>;

export const STATUS_LABEL: Record<DriftStatus, string> = {
  ok: "OK",
  warning: "WARNING",
  drift: "DRIFT",
  insufficient_data: "VERİ YETERSİZ",
};

export const THRESHOLDS = { warning: 0.1, drift: 0.25 } as const;

/** Stable color per feature: index in the sorted feature list; beyond 8 → neutral. */
export function seriesColor(index: number): string {
  return index >= 0 && index < SERIES.length ? SERIES[index] : OVERFLOW_SERIES;
}
