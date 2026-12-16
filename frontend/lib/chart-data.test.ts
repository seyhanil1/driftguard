import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { buildDistribution, buildTimeSeries, yMax, yTicks } from "./chart-data.ts";
import type { DistributionResponse, HistoryResponse } from "./types.ts";

const pt = (end: string, psi: number | null, ks: number | null = null) => ({
  window_start: end,
  window_end: end,
  evaluated_at: end,
  status: "ok" as const,
  psi_score: psi,
  ks_stat: ks,
  ks_pvalue: null,
  wasserstein_dist: null,
  chi2_stat: null,
  chi2_pvalue: null,
  missing_rate: null,
  out_of_range_rate: null,
  current_size: 10,
});

const history: HistoryResponse = {
  model_id: "m",
  since: "2026-01-01T00:00:00Z",
  series: [
    { feature_name: "b.feature", feature_type: "numeric", points: [pt("2026-01-01T02:00:00Z", 0.3, 0.2), pt("2026-01-01T01:00:00Z", 0.1, 0.1)] },
    { feature_name: "a", feature_type: "categorical", points: [pt("2026-01-01T01:00:00Z", 0.05), pt("2026-01-01T03:00:00Z", null)] },
    { feature_name: "empty", feature_type: "numeric", points: [pt("2026-01-01T01:00:00Z", null)] },
  ],
};

describe("buildTimeSeries", () => {
  it("merges features by window_end, sorted by time, in the requested color order", () => {
    const ts = buildTimeSeries(history, "psi", ["a", "b.feature"]);
    assert.deepEqual(ts.features, ["a", "b.feature"]); // "empty" has no PSI values → dropped
    assert.equal(ts.rows.length, 3); // 01:00, 02:00, 03:00
    assert.ok(ts.rows[0].t < ts.rows[1].t && ts.rows[1].t < ts.rows[2].t);
    assert.equal(ts.rows[0].s0, 0.05); // a @ 01:00
    assert.equal(ts.rows[0].s1, 0.1); // b.feature @ 01:00 (keys are s<i>, not feature names)
    assert.equal(ts.rows[1].s0, undefined);
    assert.equal(ts.rows[2].s0, null);
    assert.equal(ts.max, 0.3);
  });

  it("KS mode skips features without KS (categorical)", () => {
    const ts = buildTimeSeries(history, "ks", ["a", "b.feature"]);
    assert.deepEqual(ts.features, ["b.feature"]);
    assert.equal(ts.max, 0.2);
  });

  it("handles missing data", () => {
    assert.deepEqual(buildTimeSeries(undefined, "psi", []).rows, []);
  });
});

describe("yMax", () => {
  it("always keeps the 0.25 drift line visible for PSI; KS is 0..1", () => {
    assert.equal(yMax("psi", 0.05), 0.3);
    assert.equal(yMax("psi", 1.4), 1.6);
    assert.equal(yMax("ks", 0.2), 1);
  });
});

describe("yTicks", () => {
  it("sqrt scale always shows both thresholds; linear/KS use automatic ticks", () => {
    const ticks = yTicks("psi", "sqrt", 0.05) ?? [];
    assert.ok(ticks.includes(0.1) && ticks.includes(0.25));
    assert.deepEqual(yTicks("psi", "sqrt", 2.8), [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3]);
    assert.equal(yTicks("psi", "linear", 2.8), undefined);
    assert.equal(yTicks("ks", "sqrt", 0.5), undefined);
  });
});

describe("buildDistribution", () => {
  const numeric = {
    bins: [{ index: 0, lower: 0, upper: 10, reference_count: 50, reference_fraction: 0.5, current_count: 2, current_fraction: 0.2 }],
    categories: null,
  } as unknown as DistributionResponse;
  const categorical = {
    bins: null,
    categories: [{ category: "crypto", reference_count: 0, reference_fraction: 0, current_count: 9, current_fraction: 0.3, unseen_in_reference: true }],
  } as unknown as DistributionResponse;

  it("scales fractions to percent or returns counts", () => {
    assert.equal(buildDistribution(numeric, "fraction")[0].reference, 50);
    assert.equal(buildDistribution(numeric, "fraction")[0].current, 20);
    assert.equal(buildDistribution(numeric, "count")[0].current, 2);
  });
  it("flags categories unseen in the reference", () => {
    const [row] = buildDistribution(categorical, "fraction");
    assert.equal(row.unseen, true);
    assert.equal(row.current, 30);
  });
  it("is empty without data", () => assert.deepEqual(buildDistribution(undefined, "count"), []));
});
