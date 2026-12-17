"use client";

import { useState } from "react";
import { ApiError, paths, request } from "@/lib/api";
import { featureLabel, timeAgo } from "@/lib/format";
import type { Alert, AlertState } from "@/lib/types";
import type { ApiResult } from "@/lib/use-api";
import { Check } from "./icons";
import { Card, EmptyNote, InlineError, Skeleton, StatusBadge, WebhookBadge } from "./ui";

const TABS: { state: AlertState; label: string }[] = [
  { state: "open", label: "Aktif" },
  { state: "acknowledged", label: "Onaylanmış" },
  { state: "resolved", label: "Çözülmüş" },
];

interface Props {
  alerts: ApiResult<Alert[]>;
  now: number;
  onSelectFeature: (feature: string) => void;
  readOnly?: boolean;
}

export function AlertsFeed({ alerts, now, onSelectFeature, readOnly = false }: Props) {
  const [tab, setTab] = useState<AlertState>("open");
  const [patched, setPatched] = useState<Record<number, Alert>>({});
  const [busy, setBusy] = useState<number | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const { data, loading, error, refresh, refreshing } = alerts;

  // A just-acknowledged alert shows as such immediately; the next poll confirms (or supersedes) it.
  const merged = (data ?? []).map((a) => {
    const p = patched[a.id];
    return p && a.state === "open" && p.state === "acknowledged" ? p : a;
  });
  const counts: Record<AlertState, number> = { open: 0, acknowledged: 0, resolved: 0 };
  for (const a of merged) counts[a.state] += 1;
  const shown = merged
    .filter((a) => a.state === tab)
    .sort((a, b) =>
      a.severity === b.severity
        ? Date.parse(b.last_seen_at) - Date.parse(a.last_seen_at)
        : a.severity === "drift"
          ? -1
          : 1,
    );

  async function acknowledge(id: number) {
    setBusy(id);
    setFailure(null);
    try {
      const updated = await request<Alert>(paths.acknowledge(id), { method: "POST" });
      setPatched((prev) => ({ ...prev, [id]: updated }));
      refresh();
    } catch (e) {
      setFailure(e instanceof ApiError ? e.message : "Alarm onaylanamadı");
    } finally {
      setBusy(null);
    }
  }

  return (
    <Card
      title="Alarmlar"
      subtitle="Drift / warning alarmları ve webhook teslim durumu"
      dim={refreshing && !!data}
      className="flex h-full flex-col"
    >
      <div className="mb-3 flex gap-1 rounded-lg border border-line p-0.5 text-xs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.state}
            role="tab"
            aria-selected={tab === t.state}
            onClick={() => setTab(t.state)}
            className={`flex-1 rounded-md px-2 py-1.5 font-medium transition-colors ${
              tab === t.state ? "bg-surface-2 text-ink" : "text-ink-2 hover:text-ink"
            }`}
          >
            {t.label}
            <span className="tabular ml-1.5 text-ink-3">{counts[t.state]}</span>
          </button>
        ))}
      </div>

      {failure && (
        <div className="mb-3">
          <InlineError message={failure} />
        </div>
      )}
      {error && !data && <InlineError message={error.message} onRetry={refresh} />}
      {loading && (
        <div className="space-y-3" aria-busy="true" aria-label="Alarmlar yükleniyor">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-20 w-full" />
          ))}
        </div>
      )}
      {data && shown.length === 0 && (
        <EmptyNote>
          {tab === "open"
            ? "Aktif alarm yok — her şey yolunda."
            : tab === "acknowledged"
              ? "Onaylanmış alarm yok."
              : "Çözülmüş alarm yok."}
        </EmptyNote>
      )}
      {data && shown.length > 0 && (
        <ul className="-mr-2 max-h-[34rem] space-y-2.5 overflow-y-auto pr-2">
          {shown.map((a) => (
            <li
              key={a.id}
              className="rounded-lg border border-line bg-page/50 p-3"
              style={{
                borderLeftWidth: 3,
                borderLeftColor: a.severity === "drift" ? "#dc3c3d" : "#fbb315",
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <StatusBadge status={a.severity} size="sm" />
                  <button
                    type="button"
                    onClick={() => onSelectFeature(a.feature_name)}
                    className="truncate text-sm font-semibold text-ink underline-offset-2 hover:underline"
                    title="Bu özelliğe odaklan"
                  >
                    {featureLabel(a.feature_name)}
                  </button>
                </div>
                <span className="shrink-0 text-[11px] text-ink-3">{timeAgo(a.last_seen_at, now)}</span>
              </div>
              <p className="mt-1.5 break-words text-xs text-ink-2">{a.message}</p>
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <WebhookBadge status={a.webhook_status} attempts={a.webhook_attempts} />
                  {a.occurrences > 1 && (
                    <span className="tabular text-[11px] text-ink-3">{a.occurrences}× tekrar</span>
                  )}
                </div>
                {a.state === "open" && !readOnly && (
                  <button
                    type="button"
                    disabled={busy === a.id}
                    onClick={() => void acknowledge(a.id)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-line-strong px-2.5 py-1 text-xs font-medium hover:border-good/60 hover:bg-good/10 disabled:cursor-wait disabled:opacity-60"
                  >
                    <Check width={13} height={13} />
                    {busy === a.id ? "Onaylanıyor…" : "Onayla (Acknowledge)"}
                  </button>
                )}
                {a.state === "acknowledged" && (
                  <span className="text-[11px] text-ink-3">
                    onaylandı · {timeAgo(a.acknowledged_at, now)}
                  </span>
                )}
                {a.state === "resolved" && (
                  <span className="text-[11px] text-ink-3">çözüldü · {timeAgo(a.resolved_at, now)}</span>
                )}
              </div>
              {a.webhook_status === "failed" && a.webhook_last_error && (
                <p className="mt-2 break-words text-[11px] text-crit">{a.webhook_last_error}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
