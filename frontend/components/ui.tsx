import type { ReactNode } from "react";
import { STATUS_COLOR, STATUS_LABEL } from "@/lib/colors";
import type { DriftStatus, WebhookStatus } from "@/lib/types";
import { AlertOctagon, AlertTriangle, CheckCircle, MinusCircle } from "./icons";

export function StatusBadge({
  status,
  size = "md",
}: {
  status: DriftStatus | "warning" | "drift";
  size?: "sm" | "md";
}) {
  const color = STATUS_COLOR[status];
  const Icon =
    status === "ok"
      ? CheckCircle
      : status === "warning"
        ? AlertTriangle
        : status === "drift"
          ? AlertOctagon
          : MinusCircle;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-semibold tracking-wide whitespace-nowrap ${
        size === "sm" ? "px-2 py-0.5 text-[10px]" : "px-2.5 py-1 text-xs"
      }`}
      style={{
        color,
        borderColor: `${color}55`,
        background: `${color}1a`,
      }}
    >
      <Icon width={size === "sm" ? 12 : 14} height={size === "sm" ? 12 : 14} />
      {STATUS_LABEL[status]}
    </span>
  );
}

const WEBHOOK: Record<WebhookStatus, { label: string; color: string }> = {
  delivered: { label: "Webhook iletildi", color: "#0aac23" },
  pending: { label: "Webhook bekliyor", color: "#fbb315" },
  failed: { label: "Webhook başarısız", color: "#dc3c3d" },
  disabled: { label: "Webhook kapalı", color: "#9c9c9c" },
};

export function WebhookBadge({ status, attempts }: { status: WebhookStatus; attempts: number }) {
  const { label, color } = WEBHOOK[status];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium"
      style={{ color, borderColor: `${color}44`, background: `${color}14` }}
      title={attempts > 0 ? `${attempts} deneme` : undefined}
    >
      <span className="size-1.5 rounded-full" style={{ background: color }} aria-hidden />
      {label}
      {attempts > 1 && <span className="tabular opacity-70">×{attempts}</span>}
    </span>
  );
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className = "",
  dim = false,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  /** Previous data is still shown while a refetch runs. */
  dim?: boolean;
}) {
  return (
    <section className={`rounded-xl border border-line bg-surface ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-5 pt-4">
          <div>
            {title && <h2 className="text-sm font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-ink-2">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className={`px-5 pb-5 pt-3 transition-opacity ${dim ? "opacity-60" : ""}`}>
        {children}
      </div>
    </section>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`skeleton ${className}`} aria-hidden />;
}

export function InlineError({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-center justify-between gap-3 rounded-lg border border-crit/40 bg-crit/10 px-3 py-2 text-xs text-ink"
    >
      <span>
        <span className="font-semibold text-crit">Hata: </span>
        {message}
      </span>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-md border border-line-strong px-2 py-1 text-[11px] font-medium hover:bg-surface-2"
        >
          Tekrar dene
        </button>
      )}
    </div>
  );
}

export function EmptyNote({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-full min-h-32 items-center justify-center rounded-lg border border-dashed border-line px-4 py-8 text-center text-xs text-ink-2">
      {children}
    </div>
  );
}
