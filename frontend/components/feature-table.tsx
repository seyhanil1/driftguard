"use client";

import type { ApiResult } from "@/lib/use-api";
import { seriesColor } from "@/lib/colors";
import { STATUS_RANK, featureLabel, fmtInt, fmtMetric, fmtNum, fmtP, fmtPct } from "@/lib/format";
import type { DriftResponse, FeatureDrift } from "@/lib/types";
import { Card, InlineError, Skeleton, StatusBadge } from "./ui";

function psiTone(psi: number | null): string {
  if (psi === null) return "text-ink-3";
  if (psi >= 0.25) return "text-crit font-semibold";
  if (psi >= 0.1) return "text-warn font-semibold";
  return "text-ink";
}

function rateTone(rate: number | null): string {
  if (rate === null || rate === 0) return "text-ink-2";
  if (rate >= 0.2) return "text-crit font-semibold";
  if (rate >= 0.05) return "text-warn font-semibold";
  return "text-ink";
}

export function sortReports(reports: FeatureDrift[]): FeatureDrift[] {
  return [...reports].sort(
    (a, b) =>
      STATUS_RANK[b.status] - STATUS_RANK[a.status] ||
      (b.psi_score ?? -1) - (a.psi_score ?? -1) ||
      a.feature_name.localeCompare(b.feature_name),
  );
}

interface Props {
  drift: ApiResult<DriftResponse>;
  selected: string | null;
  onSelect: (feature: string) => void;
  colorIndex: (feature: string) => number;
}

export function FeatureTable({ drift, selected, onSelect, colorIndex }: Props) {
  const { data, loading, error, refresh, refreshing } = drift;

  return (
    <Card
      title="Özellik Sağlık Tablosu"
      subtitle={
        data
          ? `${fmtInt(data.sample_count)} tahmin · pencere sonu ${new Date(
              data.window_end,
            ).toLocaleString("tr-TR")} · bir satıra tıklayarak dağılımı odaklayın`
          : "Referans ile güncel pencere karşılaştırması"
      }
      actions={data ? <StatusBadge status={data.overall_status} /> : undefined}
      dim={refreshing && !!data}
    >
      {error && !data && <InlineError message={error.message} onRetry={refresh} />}
      {error && data && (
        <div className="mb-3">
          <InlineError message={`Yenileme başarısız: ${error.message}`} onRetry={refresh} />
        </div>
      )}
      {loading && (
        <div className="space-y-2" aria-busy="true" aria-label="Tablo yükleniyor">
          {Array.from({ length: 7 }, (_, i) => (
            <Skeleton key={i} className="h-9 w-full" />
          ))}
        </div>
      )}
      {data && (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[860px] border-separate border-spacing-0 text-sm">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-ink-3">
                <Th>Özellik</Th>
                <Th>Tip</Th>
                <Th right>PSI</Th>
                <Th right>KS / χ² p</Th>
                <Th right>Wasserstein</Th>
                <Th right>Eksik</Th>
                <Th right>Aralık dışı</Th>
                <Th right>n</Th>
                <Th>Durum</Th>
              </tr>
            </thead>
            <tbody>
              {sortReports(data.reports).map((r) => {
                const active = r.feature_name === selected;
                const isCat = r.feature_type === "categorical";
                return (
                  <tr
                    key={r.feature_name}
                    tabIndex={0}
                    aria-selected={active}
                    onClick={() => onSelect(r.feature_name)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelect(r.feature_name);
                      }
                    }}
                    className={`cursor-pointer transition-colors hover:bg-surface-2 ${
                      active ? "bg-accent/10" : ""
                    }`}
                  >
                    <Td first active={active}>
                      <span className="flex items-center gap-2">
                        <span
                          className="size-2.5 shrink-0 rounded-sm"
                          style={{ background: seriesColor(colorIndex(r.feature_name)) }}
                          aria-hidden
                        />
                        <span className="font-medium">{featureLabel(r.feature_name)}</span>
                        {r.feature_name === "__prediction__" && (
                          <span className="rounded border border-line px-1 text-[10px] text-ink-3">
                            model çıktısı
                          </span>
                        )}
                      </span>
                    </Td>
                    <Td className="text-ink-2">{isCat ? "kategorik" : "sayısal"}</Td>
                    <Td right className={`tabular ${psiTone(r.psi_score)}`}>
                      {fmtNum(r.psi_score)}
                    </Td>
                    <Td right className="tabular">
                      <span className="mr-1 text-[10px] text-ink-3">{isCat ? "χ²" : "KS"}</span>
                      {fmtP(isCat ? r.chi2_pvalue : r.ks_pvalue)}
                    </Td>
                    <Td right className="tabular">
                      {fmtMetric(r.wasserstein_dist)}
                    </Td>
                    <Td right className={`tabular ${rateTone(r.missing_rate)}`}>
                      {fmtPct(r.missing_rate)}
                    </Td>
                    <Td right className={`tabular ${rateTone(r.out_of_range_rate)}`}>
                      {isCat ? "—" : fmtPct(r.out_of_range_rate)}
                    </Td>
                    <Td right className="tabular text-ink-2">
                      {fmtInt(r.current_size)}
                    </Td>
                    <Td last>
                      <StatusBadge status={r.status} size="sm" />
                    </Td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {data.reports.length === 0 && (
            <p className="py-6 text-center text-xs text-ink-2">
              Bu model için referans dağılımı tanımlı özellik yok.
            </p>
          )}
          {data.features_without_reference.length > 0 && (
            <p className="mt-3 text-xs text-ink-3">
              Referansı olmayan (izlenmeyen) özellikler: {data.features_without_reference.join(", ")}
            </p>
          )}
        </div>
      )}
    </Card>
  );
}

function Th({ children, right }: { children: React.ReactNode; right?: boolean }) {
  return (
    <th
      scope="col"
      className={`border-b border-line px-3 py-2 font-medium ${right ? "text-right" : ""}`}
    >
      {children}
    </th>
  );
}

function Td({
  children,
  right,
  first,
  last,
  active,
  className = "",
}: {
  children: React.ReactNode;
  right?: boolean;
  first?: boolean;
  last?: boolean;
  active?: boolean;
  className?: string;
}) {
  return (
    <td
      className={`border-b border-line/60 px-3 py-2.5 ${right ? "text-right" : ""} ${
        first ? `border-l-2 ${active ? "border-l-accent" : "border-l-transparent"}` : ""
      } ${last ? "pr-4" : ""} ${className}`}
    >
      {children}
    </td>
  );
}
