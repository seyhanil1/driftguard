"use client";

import { useState } from "react";
import { Check, Copy, Shield } from "./icons";

const STEPS: { title: string; hint?: string; cmd: string }[] = [
  {
    title: "1. Backend'i başlat (Docker gerekmez: SQLite + bellek içi cache)",
    cmd: "cd backend; .venv\\Scripts\\activate; uvicorn app.main:app --port 8000",
  },
  {
    title: "2. Simülatörü çalıştır (model kaydeder, referansı yükler, 4 senaryoyu akıtır)",
    hint: "Repo kök dizininden, aynı sanal ortamla",
    cmd: "python -m simulator.run --api-url http://127.0.0.1:8000 --speed fast",
  },
  {
    title: "3. Bu sayfayı yenile — model listede belirir",
    cmd: "# Canlı İzleme anahtarını açıp senaryoları izleyebilirsin",
  },
];

function Command({ cmd }: { cmd: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable (insecure context): the text is selectable anyway */
    }
  }
  return (
    <div className="mt-2 flex items-center justify-between gap-3 rounded-lg border border-line bg-page px-3 py-2">
      <code className="overflow-x-auto whitespace-nowrap font-mono text-xs text-ink">{cmd}</code>
      <button
        type="button"
        onClick={() => void copy()}
        aria-label="Komutu kopyala"
        className="shrink-0 rounded-md p-1.5 text-ink-2 hover:bg-surface-2 hover:text-ink"
      >
        {copied ? <Check className="text-good" /> : <Copy />}
      </button>
    </div>
  );
}

export function EmptyState() {
  return (
    <div className="mx-auto mt-10 max-w-2xl rounded-2xl border border-line bg-surface p-8">
      <div className="grid size-11 place-items-center rounded-xl bg-accent/15 text-accent">
        <Shield width={24} height={24} />
      </div>
      <h1 className="mt-4 text-xl font-semibold tracking-tight">Henüz izlenen bir model yok</h1>
      <p className="mt-1.5 text-sm text-ink-2">
        DriftGuard çalışıyor ama kayıtlı model bulunamadı. Simülatörle birkaç dakikada gerçekçi bir
        kredi riski modeli ve drift senaryoları oluşturabilirsin:
      </p>
      <ol className="mt-6 space-y-5">
        {STEPS.map((s) => (
          <li key={s.title}>
            <div className="text-sm font-medium">{s.title}</div>
            {s.hint && <div className="text-xs text-ink-3">{s.hint}</div>}
            <Command cmd={s.cmd} />
          </li>
        ))}
      </ol>
      <p className="mt-6 text-xs text-ink-3">
        Kendi modelin için: <code className="font-mono">pip install -e ./sdk</code> ve{" "}
        <code className="font-mono">DriftGuardAdmin.register_model(...)</code> — ayrıntılar{" "}
        <code className="font-mono">sdk/README.md</code> içinde.
      </p>
    </div>
  );
}

export function BackendDown({
  message,
  code,
  onRetry,
}: {
  message: string;
  code?: string;
  onRetry: () => void;
}) {
  const config = code === "not_configured";
  return (
    <div className="mx-auto mt-10 max-w-2xl rounded-2xl border border-crit/40 bg-surface p-8" role="alert">
      <h1 className="text-xl font-semibold tracking-tight text-crit">
        {config ? "Panel yapılandırılmamış" : "DriftGuard API'sine ulaşılamıyor"}
      </h1>
      <p className="mt-2 text-sm text-ink-2">{message}</p>
      {config ? (
        <>
          <p className="mt-4 text-sm text-ink-2">
            Üretim modunda panel sunucusuna yönetici anahtarını ortam değişkeniyle verin
            (tarayıcıya asla gönderilmez):
          </p>
          <Command cmd="DRIFTGUARD_ADMIN_KEY=<anahtar> DRIFTGUARD_API_URL=http://api:8000 npm start" />
        </>
      ) : (
        <>
          <p className="mt-4 text-sm text-ink-2">Backend servisinin çalıştığından emin olun:</p>
          <Command cmd="cd backend; .venv\Scripts\activate; uvicorn app.main:app --port 8000" />
          <p className="mt-3 text-xs text-ink-3">
            Panel varsayılan olarak <code className="font-mono">http://127.0.0.1:8000</code>{" "}
            adresine bağlanır; değiştirmek için <code className="font-mono">DRIFTGUARD_API_URL</code>{" "}
            ortam değişkenini kullanın.
          </p>
        </>
      )}
      <button
        type="button"
        onClick={onRetry}
        className="mt-5 rounded-lg bg-accent px-3.5 py-2 text-sm font-medium text-white hover:brightness-110"
      >
        Tekrar dene
      </button>
    </div>
  );
}
