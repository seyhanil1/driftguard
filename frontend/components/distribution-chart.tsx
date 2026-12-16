"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { buildDistribution, type DistRow } from "@/lib/chart-data";
import { seriesColor } from "@/lib/colors";
import { featureLabel, fmtInt, fmtNum, fmtPct } from "@/lib/format";
import type { DistributionResponse } from "@/lib/types";
import type { ApiResult } from "@/lib/use-api";
import { Card, EmptyNote, InlineError, Skeleton } from "./ui";

const REFERENCE_COLOR = "#7a7a7a";

interface TipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: DistRow }>;
}

interface Props {
  dist: ApiResult<DistributionResponse>;
  feature: string | null;
  colorIdx: number;
}

export function DistributionChart({ dist, feature, colorIdx }: Props) {
  const [mode, setMode] = useState<"fraction" | "count">("fraction");
  const { data, loading, error, refresh, refreshing } = dist;
  const rows = buildDistribution(data, mode);
  const color = seriesColor(colorIdx);
  const unit = mode === "fraction" ? "%" : "";

  const fmtVal = (v: number | null | undefined) =>
    v === null || v === undefined
      ? "—"
      : mode === "fraction"
        ? `%${fmtNum(v, 1)}`
        : fmtInt(Math.round(v));

  const Tip = ({ active, payload }: TipProps) => {
    const row = payload?.[0]?.payload;
    if (!active || !row) return null;
    return (
      <div className="min-w-48 rounded-lg border border-line-strong bg-[#111] px-3 py-2 text-xs shadow-xl">
        <div className="mb-1.5 font-medium text-ink">
          {row.label}
          {row.unseen && (
            <span className="ml-2 rounded bg-crit/20 px-1.5 py-0.5 text-[10px] font-semibold text-crit">
              REFERANSTA YOK
            </span>
          )}
        </div>
        {row.range && <div className="mb-1 text-[11px] text-ink-3">{row.range}</div>}
        <TipRow color={REFERENCE_COLOR} name="Referans" value={fmtVal(row.reference)} sub={`n=${fmtInt(row.referenceCount)}`} />
        <TipRow color={color} name="Güncel" value={fmtVal(row.current)} sub={`n=${fmtInt(row.currentCount)}`} />
      </div>
    );
  };

  return (
    <Card
      title={
        <>
          Referans vs. Güncel Dağılım
          {feature && (
            <span className="ml-2 inline-flex items-center gap-1.5 rounded-md border border-line px-2 py-0.5 align-middle text-xs font-medium">
              <span className="size-2 rounded-sm" style={{ background: color }} aria-hidden />
              {featureLabel(feature)}
            </span>
          )}
        </>
      }
      subtitle={
        data
          ? `Referans n=${fmtInt(data.reference_size)} · güncel pencere n=${fmtInt(data.current_size)}`
          : "Tablodan bir özellik seçin"
      }
      dim={refreshing && !!data}
      actions={
        <div className="inline-flex rounded-lg border border-line p-0.5 text-xs" role="group" aria-label="Gösterim">
          {(
            [
              ["fraction", "Oran"],
              ["count", "Adet"],
            ] as const
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => setMode(m)}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                mode === m ? "bg-surface-2 text-ink" : "text-ink-2 hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      }
    >
      {!feature && <EmptyNote>Dağılımı görmek için tablodan bir özellik seçin.</EmptyNote>}
      {feature && error && !data && <InlineError message={error.message} onRetry={refresh} />}
      {feature && loading && <Skeleton className="h-72 w-full" />}
      {feature && data && rows.length === 0 && (
        <EmptyNote>Bu özellik için gösterilecek dağılım verisi yok.</EmptyNote>
      )}
      {feature && data && rows.length > 0 && (
        <>
          <div className="mb-2 flex items-center gap-4 text-xs text-ink-2">
            <span className="flex items-center gap-2">
              <span className="size-2.5 rounded-sm" style={{ background: REFERENCE_COLOR }} aria-hidden />
              Referans
            </span>
            <span className="flex items-center gap-2">
              <span className="size-2.5 rounded-sm" style={{ background: color }} aria-hidden />
              Güncel
            </span>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2} barCategoryGap="22%">
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="label"
                  stroke="#474747"
                  tickLine={false}
                  interval={0}
                  fontSize={11}
                  height={rows.length > 7 ? 54 : 30}
                  angle={rows.length > 7 ? -30 : 0}
                  textAnchor={rows.length > 7 ? "end" : "middle"}
                  tickFormatter={(l: string, i: number) =>
                    rows[i]?.unseen ? `${l.length > 14 ? `${l.slice(0, 13)}…` : l} ★` : l.length > 14 ? `${l.slice(0, 13)}…` : l
                  }
                />
                <YAxis
                  stroke="#474747"
                  tickLine={false}
                  axisLine={false}
                  width={44}
                  fontSize={11}
                  unit={unit}
                  tickFormatter={(v: number) => fmtNum(v, mode === "fraction" ? 0 : 0)}
                />
                <Tooltip
                  content={(p) => <Tip {...(p as TipProps)} />}
                  cursor={{ fill: "rgba(255,255,255,0.05)" }}
                  isAnimationActive={false}
                />
                <Bar dataKey="reference" fill={REFERENCE_COLOR} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="current" fill={color} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2">
            <span>
              Eksik değer: referans <b className="text-ink">{fmtPct(data.reference_missing_rate)}</b> →
              güncel <b className="text-ink">{fmtPct(data.current_missing_rate)}</b>
            </span>
            {data.bins && (
              <span>
                Referans aralığı dışı: altı{" "}
                <b className="text-ink">{fmtInt(data.current_below_reference_range)}</b> · üstü{" "}
                <b className="text-ink">{fmtInt(data.current_above_reference_range)}</b>
                <span className="text-ink-3"> (uç kutulara da dahildir)</span>
              </span>
            )}
            {rows.some((r) => r.unseen) && (
              <span className="text-crit">★ referansta hiç görülmemiş kategori</span>
            )}
          </div>

          <details className="mt-3 text-xs">
            <summary className="cursor-pointer text-ink-2 hover:text-ink">Tablo olarak göster</summary>
            <div className="mt-2 max-h-56 overflow-auto rounded-lg border border-line">
              <table className="w-full text-left">
                <thead className="sticky top-0 bg-surface-2 text-[11px] uppercase text-ink-3">
                  <tr>
                    <th className="px-3 py-1.5 font-medium">Kutu / kategori</th>
                    <th className="px-3 py-1.5 text-right font-medium">Referans</th>
                    <th className="px-3 py-1.5 text-right font-medium">Güncel</th>
                  </tr>
                </thead>
                <tbody>
                  {buildDistribution(data, "fraction").map((r, i) => (
                    <tr key={`${r.label}-${i}`} className="border-t border-line/60">
                      <td className="px-3 py-1.5">
                        {r.range ?? r.label}
                        {r.unseen && <span className="ml-2 text-crit">★ yeni</span>}
                      </td>
                      <td className="tabular px-3 py-1.5 text-right">%{fmtNum(r.reference, 1)} · {fmtInt(r.referenceCount)}</td>
                      <td className="tabular px-3 py-1.5 text-right">
                        {r.current === null ? "—" : `%${fmtNum(r.current, 1)}`} · {fmtInt(r.currentCount)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </Card>
  );
}

function TipRow({ color, name, value, sub }: { color: string; name: string; value: string; sub: string }) {
  return (
    <div className="flex items-center justify-between gap-4 py-0.5">
      <span className="flex items-center gap-2 text-ink-2">
        <span className="size-2 rounded-sm" style={{ background: color }} aria-hidden />
        {name}
      </span>
      <span>
        <span className="tabular text-sm font-semibold text-ink">{value}</span>
        <span className="ml-2 tabular text-[11px] text-ink-3">{sub}</span>
      </span>
    </div>
  );
}
