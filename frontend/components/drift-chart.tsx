"use client";

import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { buildTimeSeries, yMax, yTicks, type Metric, type YScale } from "@/lib/chart-data";
import { THRESHOLDS, seriesColor } from "@/lib/colors";
import { featureLabel, fmtClock, fmtDateTime, fmtNum } from "@/lib/format";
import type { HistoryResponse } from "@/lib/types";
import type { ApiResult } from "@/lib/use-api";
import { Card, EmptyNote, InlineError, Skeleton } from "./ui";

interface TipProps {
  active?: boolean;
  label?: number | string;
  payload?: ReadonlyArray<{ dataKey?: string | number; value?: unknown }>;
}

interface Props {
  history: ApiResult<HistoryResponse>;
  order: string[];
  selected: string | null;
  onSelect: (feature: string) => void;
}

export function DriftChart({ history, order, selected, onSelect }: Props) {
  const [metric, setMetric] = useState<Metric>("psi");
  const [scale, setScale] = useState<YScale>("sqrt");
  const [hidden, setHidden] = useState<Set<string>>(() => new Set());
  const { data, loading, error, refresh, refreshing } = history;

  const ts = buildTimeSeries(data, metric, order);
  const span = ts.rows.length > 1 ? ts.rows[ts.rows.length - 1].t - ts.rows[0].t : 0;
  const fmtTick = span > 36 * 3600_000 ? fmtDateTime : fmtClock;
  const visible = ts.features.map((f, i) => ({ f, key: `s${i}`, color: seriesColor(order.indexOf(f)) }));

  const toggle = (f: string) =>
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(f)) next.delete(f);
      else next.add(f);
      return next;
    });

  const Tip = ({ active, label, payload }: TipProps) => {
    if (!active || !payload?.length || typeof label !== "number") return null;
    const rows = visible
      .filter((v) => !hidden.has(v.f))
      .map((v) => ({
        ...v,
        value: payload.find((p) => p.dataKey === v.key)?.value as number | null | undefined,
      }))
      .filter((r) => typeof r.value === "number")
      .sort((a, b) => (b.value as number) - (a.value as number));
    return (
      <div className="min-w-44 rounded-lg border border-line-strong bg-[#111] px-3 py-2 text-xs shadow-xl">
        <div className="mb-1.5 text-ink-2">{fmtDateTime(label)}</div>
        {rows.map((r) => (
          <div key={r.f} className="flex items-center justify-between gap-4 py-0.5">
            <span className="flex items-center gap-2 text-ink-2">
              <span className="h-0.5 w-3 rounded" style={{ background: r.color }} aria-hidden />
              {featureLabel(r.f)}
            </span>
            <span className="tabular text-sm font-semibold text-ink">
              {fmtNum(r.value as number)}
            </span>
          </div>
        ))}
      </div>
    );
  };

  return (
    <Card
      title="Drift Zaman Serisi"
      subtitle={`Değerlendirme pencerelerine göre özellik bazlı skor (kaydedilmiş raporlar)${metric === "psi" && scale === "sqrt" ? " · karekök ölçek" : ""}`}
      dim={refreshing && !!data}
      actions={
        <div className="flex flex-wrap items-center gap-2">
          {metric === "psi" && (
            <div className="inline-flex rounded-lg border border-line p-0.5 text-xs" role="group" aria-label="Eksen ölçeği">
              {(
                [
                  ["sqrt", "Karekök"],
                  ["linear", "Doğrusal"],
                ] as const
              ).map(([v, label]) => (
                <button
                  key={v}
                  type="button"
                  aria-pressed={scale === v}
                  onClick={() => setScale(v)}
                  className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                    scale === v ? "bg-surface-2 text-ink" : "text-ink-2 hover:text-ink"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <div className="inline-flex rounded-lg border border-line p-0.5 text-xs" role="group" aria-label="Metrik">
            {(["psi", "ks"] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={metric === m}
                onClick={() => setMetric(m)}
                className={`rounded-md px-3 py-1 font-medium transition-colors ${
                  metric === m ? "bg-surface-2 text-ink" : "text-ink-2 hover:text-ink"
                }`}
              >
                {m === "psi" ? "PSI" : "KS"}
              </button>
            ))}
          </div>
        </div>
      }
    >
      {error && !data && <InlineError message={error.message} onRetry={refresh} />}
      {loading && <Skeleton className="h-72 w-full" />}
      {data && ts.rows.length === 0 && (
        <EmptyNote>
          Henüz kayıtlı drift değerlendirmesi yok. Üstteki <b className="mx-1">Drift Hesapla</b>
          ile ya da simülatör çalışırken oluşan raporlar burada görünür.
        </EmptyNote>
      )}
      {data && ts.rows.length > 0 && (
        <>
          <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Seriler">
            {visible.map(({ f, color }) => {
              const off = hidden.has(f);
              const focus = f === selected;
              return (
                <button
                  key={f}
                  type="button"
                  aria-pressed={!off}
                  onClick={() => toggle(f)}
                  onDoubleClick={() => onSelect(f)}
                  aria-label={featureLabel(f)}
                  title="Tıkla: göster/gizle · çift tıkla: odakla"
                  className={`inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs transition-colors ${
                    focus ? "border-accent/70 bg-accent/10" : "border-line hover:border-line-strong"
                  } ${off ? "text-ink-3 line-through" : "text-ink"}`}
                >
                  <span
                    className="h-0.5 w-3.5 rounded"
                    style={{ background: off ? "#555" : color }}
                    aria-hidden
                  />
                  {featureLabel(f)}
                </button>
              );
            })}
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={ts.rows} margin={{ top: 8, right: 84, bottom: 0, left: 0 }}>
                <CartesianGrid vertical={false} strokeDasharray="0" />
                <XAxis
                  dataKey="t"
                  type="number"
                  scale="time"
                  domain={["dataMin", "dataMax"]}
                  tickFormatter={fmtTick}
                  stroke="#474747"
                  tickLine={false}
                  minTickGap={48}
                  fontSize={11}
                />
                <YAxis
                  domain={[0, yMax(metric, ts.max)]}
                  scale={metric === "psi" ? scale : "linear"}
                  ticks={yTicks(metric, scale, ts.max)}
                  stroke="#474747"
                  tickLine={false}
                  axisLine={false}
                  width={44}
                  fontSize={11}
                  tickFormatter={(v: number) => fmtNum(v, v < 1 ? 2 : 1)}
                />
                <Tooltip
                  content={(p) => <Tip {...(p as TipProps)} />}
                  cursor={{ stroke: "#6f6f6f", strokeWidth: 1 }}
                  isAnimationActive={false}
                />
                <ReferenceLine
                  y={THRESHOLDS.warning}
                  stroke="#fbb315"
                  strokeDasharray="5 4"
                  strokeOpacity={metric === "psi" ? 0.9 : 0.35}
                  label={{ value: "0.10 warning", position: "right", fill: "#fbb315", fontSize: 10 }}
                />
                <ReferenceLine
                  y={THRESHOLDS.drift}
                  stroke="#dc3c3d"
                  strokeDasharray="5 4"
                  strokeOpacity={metric === "psi" ? 0.9 : 0.35}
                  label={{ value: "0.25 drift", position: "right", fill: "#dc3c3d", fontSize: 10 }}
                />
                {visible
                  .filter((v) => !hidden.has(v.f))
                  .map(({ f, key, color }) => {
                    const dim = selected !== null && f !== selected;
                    return (
                      <Line
                        key={key}
                        dataKey={key}
                        type="linear"
                        stroke={color}
                        strokeWidth={f === selected ? 2.5 : 2}
                        strokeOpacity={dim ? 0.35 : 1}
                        dot={ts.rows.length <= 40 ? { r: 2.5, strokeWidth: 0, fill: color } : false}
                        activeDot={{ r: 4.5, stroke: "#191919", strokeWidth: 2 }}
                        connectNulls={false}
                        isAnimationActive={false}
                      />
                    );
                  })}
              </LineChart>
            </ResponsiveContainer>
          </div>
          {metric === "ks" && (
            <p className="mt-2 text-[11px] text-ink-3">
              Kesik çizgiler PSI eşikleridir (0.10 / 0.25); KS istatistiği 0–1 arasıdır ve bu
              eşiklere bağlı değildir. Kategorik özelliklerin KS değeri yoktur.
            </p>
          )}
        </>
      )}
    </Card>
  );
}
