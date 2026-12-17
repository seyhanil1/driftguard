import { Dashboard } from "@/components/dashboard";
import { backendConfig } from "@/lib/server/backend";

// Read DASHBOARD_READ_ONLY when the page is requested, not when it is built.
export const dynamic = "force-dynamic";

export default function Home() {
  return <Dashboard readOnly={backendConfig().readOnly} />;
}
