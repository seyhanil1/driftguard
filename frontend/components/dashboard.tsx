"use client";

import { useEffect, useMemo, useState } from "react";
import { ApiError, paths, request } from "@/lib/api";
import { STATUS_RANK } from "@/lib/format";
import type {
  Alert,
  DistributionResponse,
  DriftResponse,
  HistoryResponse,
  ModelSummary,
  Overview,
} from "@/lib/types";
import { PREDICTION_FEATURE } from "@/lib/types";
import { useApi } from "@/lib/use-api";
import { useNow } from "@/lib/use-now";
import { AlertsFeed } from "./alerts-feed";
import { DistributionChart } from "./distribution-chart";
import { DriftChart } from "./drift-chart";
import { BackendDown, EmptyState } from "./empty-state";
import { FeatureTable } from "./feature-table";
import { KpiCards } from "./kpi-cards";
import { TopBar } from "./top-bar";
import { Skeleton } from "./ui";

const LIVE_INTERVAL_MS = 5000;

export function Dashboard({ readOnly = false }: { readOnly?: boolean }) {
  const [tick, setTick] = useState(0);
  const [live, setLive] = useState(false);
  const [windowHours, setWindowHours] = useState(24);
  const [pickedModel, setPickedModel] = useState<string | null>(null);
  const [pickedFeature, setPickedFeature] = useState<string | null>(null);
  const [computing, setComputing] = useState(false);
  const [computeMessage, setComputeMessage] = useState<string | null>(null);
  const now = useNow();

  // One timer drives every panel, so they always show the same moment. Hidden tabs don't poll.
  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => {
      if (!document.hidden) setTick((t) => t + 1);
    }, LIVE_INTERVAL_MS);
    return () => clearInterval(id);
  }, [live]);

  const models = useApi<ModelSummary[]>(paths.models(), tick);
  const list = models.data;
  const model = useMemo(() => {
    if (!list || list.length === 0) return null;
    return (
      list.find((m) => m.id === pickedModel) ??
      [...list].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))[0]
    );
  }, [list, pickedModel]);
  const id = model?.id ?? null;

  const overview = useApi<Overview>(id ? paths.overview(id, windowHours) : null, tick, id);
  const drift = useApi<DriftResponse>(id ? paths.drift(id, windowHours) : null, tick, id);
  const history = useApi<HistoryResponse>(id ? paths.history(id) : null, tick, id);
  const alerts = useApi<Alert[]>(id ? paths.alerts(id) : null, tick, id);

  // Stable feature order → stable colors across every chart: schema order, prediction last.
  const order = useMemo(() => {
    const names = (model?.feature_schema ?? []).map((f) => f.name);
    const extra = new Set<string>();
    for (const r of drift.data?.reports ?? []) extra.add(r.feature_name);
    for (const s of history.data?.series ?? []) extra.add(s.feature_name);
    const all = [...names, ...[...extra].filter((n) => !names.includes(n) && n !== PREDICTION_FEATURE)];
    if (extra.has(PREDICTION_FEATURE) || model?.reference_features.includes(PREDICTION_FEATURE)) {
      all.push(PREDICTION_FEATURE);
    }
    return all;
  }, [model, drift.data, history.data]);
  const colorIndex = (f: string) => order.indexOf(f);

  // Focus: the user's pick if it still exists, else the worst feature right now.
  const reports = drift.data?.reports;
  const feature = useMemo(() => {
    if (!reports || reports.length === 0) return null;
    if (pickedFeature && reports.some((r) => r.feature_name === pickedFeature)) return pickedFeature;
    return [...reports].sort(
      (a, b) =>
        STATUS_RANK[b.status] - STATUS_RANK[a.status] || (b.psi_score ?? -1) - (a.psi_score ?? -1),
    )[0].feature_name;
  }, [reports, pickedFeature]);

  const dist = useApi<DistributionResponse>(
    id && feature ? paths.distribution(id, feature, windowHours) : null,
    tick,
    id && feature ? `${id}|${feature}` : null,
  );

  async function compute() {
    if (!id) return;
    setComputing(true);
    setComputeMessage(null);
    try {
      const res = await request<DriftResponse>(paths.drift(id, windowHours, !readOnly));
      const bad = res.reports.filter((r) => r.status === "drift").length;
      const warn = res.reports.filter((r) => r.status === "warning").length;
      setComputeMessage(
        res.overall_status === "insufficient_data"
          ? "Pencerede yeterli veri yok"
          : `Hesaplandı: ${bad} drift · ${warn} warning${readOnly ? " (kaydedilmedi)" : ""}`,
      );
      setTick((t) => t + 1);
    } catch (e) {
      setComputeMessage(`Hesaplama başarısız: ${e instanceof ApiError ? e.message : String(e)}`);
    } finally {
      setComputing(false);
      setTimeout(() => setComputeMessage(null), 8000);
    }
  }

  const selectFeature = (f: string) => setPickedFeature(f);
  const refreshing = [models, overview, drift, history, alerts, dist].some((r) => r.refreshing);
  const updatedAt = overview.updatedAt ?? models.updatedAt;

  const down = models.error && !list;
  const noModels = list && list.length === 0;

  return (
    <div className="min-h-screen">
      <TopBar
        models={list ?? []}
        modelId={id}
        onModel={(m) => {
          setPickedModel(m);
          setPickedFeature(null);
        }}
        windowHours={windowHours}
        onWindow={setWindowHours}
        live={live}
        onLive={setLive}
        onCompute={() => void compute()}
        computing={computing}
        computeMessage={computeMessage}
        refreshing={refreshing}
        updatedAt={updatedAt}
        now={now}
        disabled={!id}
      />

      <main className="mx-auto max-w-[1500px] space-y-5 px-5 py-6">
        {readOnly && (
          <p className="rounded-lg border border-accent/30 bg-accent/10 px-4 py-2.5 text-sm text-ink-2">
            <strong className="text-ink">Canlı demo.</strong> Veriler, simüle edilmiş bir kredi riski
            modeline aittir; panel salt okunurdur.{" "}
            <a className="underline underline-offset-2" href="https://github.com/seyhanil1/driftguard">
              Kaynak kodu
            </a>
          </p>
        )}
        {down && (
          <BackendDown
            message={models.error!.message}
            code={models.error!.code}
            onRetry={models.refresh}
          />
        )}
        {models.loading && !down && <LoadingSkeleton />}
        {noModels && <EmptyState />}

        {model && (
          <>
            <KpiCards overview={overview} now={now} />
            <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_26rem]">
              <div className="min-w-0 space-y-5">
                <DriftChart
                  history={history}
                  order={order}
                  selected={feature}
                  onSelect={selectFeature}
                />
                <FeatureTable
                  drift={drift}
                  selected={feature}
                  onSelect={selectFeature}
                  colorIndex={colorIndex}
                />
                <DistributionChart dist={dist} feature={feature} colorIdx={feature ? colorIndex(feature) : 0} />
              </div>
              <div className="min-w-0">
                <div className="xl:sticky xl:top-20">
                  <AlertsFeed
                    alerts={alerts}
                    now={now}
                    onSelectFeature={selectFeature}
                    readOnly={readOnly}
                  />
                </div>
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}

function LoadingSkeleton() {
  return (
    <div aria-busy="true" aria-label="Panel yükleniyor" className="space-y-5">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <Skeleton key={i} className="h-32 w-full" />
        ))}
      </div>
      <Skeleton className="h-96 w-full" />
      <Skeleton className="h-72 w-full" />
    </div>
  );
}
