"use client";

import type { ModelSummary } from "@/lib/types";
import { timeAgo } from "@/lib/format";
import { Chevron, Play, Refresh, Shield } from "./icons";

export const WINDOWS = [
  { hours: 1, label: "Son 1 saat" },
  { hours: 6, label: "Son 6 saat" },
  { hours: 24, label: "Son 24 saat" },
  { hours: 72, label: "Son 3 gün" },
] as const;

interface Props {
  models: ModelSummary[];
  modelId: string | null;
  onModel: (id: string) => void;
  windowHours: number;
  onWindow: (h: number) => void;
  live: boolean;
  onLive: (v: boolean) => void;
  onCompute: () => void;
  computing: boolean;
  computeMessage: string | null;
  refreshing: boolean;
  updatedAt: number | null;
  now: number;
  disabled: boolean;
}

function Select({
  label,
  value,
  onChange,
  children,
  disabled,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  children: React.ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className="relative inline-flex items-center">
      <span className="sr-only">{label}</span>
      <select
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        className="h-9 min-w-44 cursor-pointer appearance-none rounded-lg border border-line bg-surface pl-3 pr-8 text-sm text-ink hover:border-line-strong disabled:cursor-not-allowed disabled:opacity-50"
      >
        {children}
      </select>
      <Chevron className="pointer-events-none absolute right-2.5 text-ink-2" />
    </label>
  );
}

export function TopBar(p: Props) {
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-page/85 backdrop-blur">
      <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-x-4 gap-y-3 px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="grid size-8 place-items-center rounded-lg bg-accent/15 text-accent">
            <Shield width={18} height={18} />
          </span>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight">DriftGuard</div>
            <div className="text-[11px] text-ink-3">ML gözlemlenebilirlik</div>
          </div>
        </div>

        <div className="mx-1 hidden h-6 w-px bg-line sm:block" />

        <Select label="Model" value={p.modelId ?? ""} onChange={p.onModel} disabled={p.disabled}>
          {p.models.length === 0 && <option value="">Model yok</option>}
          {p.models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name} · {/^\d/.test(m.version) ? `v${m.version}` : m.version}
            </option>
          ))}
        </Select>

        <Select
          label="Zaman penceresi"
          value={String(p.windowHours)}
          onChange={(v) => p.onWindow(Number(v))}
          disabled={p.disabled}
        >
          {WINDOWS.map((w) => (
            <option key={w.hours} value={w.hours}>
              {w.label}
            </option>
          ))}
        </Select>

        <div className="ml-auto flex flex-wrap items-center gap-3">
          <span className="text-xs text-ink-3 tabular" aria-live="polite">
            {p.computeMessage ??
              (p.updatedAt ? `Güncellendi: ${timeAgo(p.updatedAt, p.now)}` : "Yükleniyor…")}
          </span>

          <button
            type="button"
            role="switch"
            aria-checked={p.live}
            disabled={p.disabled}
            onClick={() => p.onLive(!p.live)}
            className={`group flex h-9 items-center gap-2.5 rounded-lg border px-3 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
              p.live
                ? "border-good/50 bg-good/10 text-ink"
                : "border-line bg-surface text-ink-2 hover:border-line-strong"
            }`}
          >
            <span
              className={`size-2 rounded-full ${p.live ? "live-dot bg-good" : "bg-ink-3"}`}
              aria-hidden
            />
            Canlı İzleme
            <span className="text-[11px] text-ink-3">5 sn</span>
            <span
              className={`relative h-4 w-7 rounded-full transition-colors ${
                p.live ? "bg-good" : "bg-[#3a3a3a]"
              }`}
              aria-hidden
            >
              <span
                className={`absolute top-0.5 size-3 rounded-full bg-white transition-all ${
                  p.live ? "left-3.5" : "left-0.5"
                }`}
              />
            </span>
          </button>

          <button
            type="button"
            onClick={p.onCompute}
            disabled={p.disabled || p.computing}
            className="flex h-9 items-center gap-2 rounded-lg bg-accent px-3.5 text-sm font-medium text-white hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {p.computing ? (
              <Refresh className="animate-spin" />
            ) : (
              <Play width={14} height={14} />
            )}
            {p.computing ? "Hesaplanıyor…" : "Drift Hesapla"}
          </button>
        </div>
      </div>
      <div
        className={`h-px bg-gradient-to-r from-transparent via-accent to-transparent transition-opacity ${
          p.refreshing ? "opacity-70" : "opacity-0"
        }`}
        aria-hidden
      />
    </header>
  );
}
