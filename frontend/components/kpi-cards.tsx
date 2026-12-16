import type { ApiResult } from "@/lib/use-api";
import { fmtInt, fmtMs, timeAgo } from "@/lib/format";
import type { Overview } from "@/lib/types";
import { Bell } from "./icons";
import { InlineError, Skeleton, StatusBadge } from "./ui";

function Kpi({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-xl border border-line bg-surface p-5">
      <div className="text-xs font-medium uppercase tracking-wider text-ink-3">{label}</div>
      <div className="mt-2 min-h-10 text-3xl font-semibold tracking-tight tabular">{children}</div>
      <div className="mt-1 min-h-4 text-xs text-ink-2">{hint}</div>
    </div>
  );
}

export function KpiCards({ overview, now }: { overview: ApiResult<Overview>; now: number }) {
  const { data: o, loading, error, refresh } = overview;

  if (loading) {
    return (
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4" aria-busy="true" aria-label="KPI yükleniyor">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="rounded-xl border border-line bg-surface p-5">
            <Skeleton className="h-3 w-24" />
            <Skeleton className="mt-4 h-8 w-32" />
            <Skeleton className="mt-3 h-3 w-40" />
          </div>
        ))}
      </div>
    );
  }
  if (!o) return error ? <InlineError message={error.message} onRetry={refresh} /> : null;

  const a = o.active_alerts;
  return (
    <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
      <Kpi
        label="Toplam Tahmin"
        hint={`Son ${o.window_hours} sa: ${fmtInt(o.window_predictions)} · son kayıt ${timeAgo(
          o.last_prediction_at,
          now,
        )}`}
      >
        {fmtInt(o.total_predictions)}
      </Kpi>
      <Kpi
        label="Gecikme (ms)"
        hint={`ortalama / p95 · son ${o.window_hours} sa`}
      >
        <span>{fmtMs(o.avg_latency_ms)}</span>
        <span className="mx-1.5 text-xl text-ink-3">/</span>
        <span>{fmtMs(o.p95_latency_ms)}</span>
      </Kpi>
      <Kpi
        label="Genel Drift Durumu"
        hint={
          o.latest_drift
            ? `Son değerlendirme ${timeAgo(o.latest_drift.evaluated_at, now)}`
            : "Henüz kayıtlı değerlendirme yok — “Drift Hesapla”"
        }
      >
        <div className="pt-1">
          <StatusBadge status={o.drift_status} />
        </div>
      </Kpi>
      <Kpi
        label="Aktif Alarm"
        hint={
          a.total > 0 ? (
            <>
              <span className="text-crit">{a.drift} drift</span> ·{" "}
              <span className="text-warn">{a.warning} warning</span>
            </>
          ) : (
            "Açık alarm yok"
          )
        }
      >
        <span className="inline-flex items-center gap-2">
          <Bell
            width={22}
            height={22}
            className={a.total > 0 ? (a.drift > 0 ? "text-crit" : "text-warn") : "text-ink-3"}
          />
          {fmtInt(a.total)}
        </span>
      </Kpi>
    </div>
  );
}
