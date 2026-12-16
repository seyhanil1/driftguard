/** Hand-written mirror of the DriftGuard API schemas the dashboard consumes. */

export type DriftStatus = "ok" | "warning" | "drift" | "insufficient_data";
export type FeatureType = "numeric" | "categorical";
export type AlertState = "open" | "acknowledged" | "resolved";
export type WebhookStatus = "disabled" | "pending" | "delivered" | "failed";

export const PREDICTION_FEATURE = "__prediction__";

export interface ModelSummary {
  id: string;
  name: string;
  version: string;
  feature_schema: { name: string; type: FeatureType }[];
  reference_features: string[];
  webhook_url: string | null;
  created_at: string;
}

export interface LatestFeatureStatus {
  feature_name: string;
  feature_type: FeatureType;
  status: DriftStatus;
  psi_score: number | null;
  ks_pvalue: number | null;
  chi2_pvalue: number | null;
  wasserstein_dist: number | null;
  missing_rate: number | null;
  out_of_range_rate: number | null;
}

export interface Overview {
  model_id: string;
  name: string;
  version: string;
  window_hours: number;
  total_predictions: number;
  window_predictions: number;
  first_prediction_at: string | null;
  last_prediction_at: string | null;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  features_monitored: number;
  latest_drift: {
    status: DriftStatus;
    window_start: string;
    window_end: string;
    evaluated_at: string;
    features: LatestFeatureStatus[];
  } | null;
  drift_status: DriftStatus;
  active_alerts: { total: number; warning: number; drift: number };
}

export interface FeatureDrift {
  id: number | null;
  feature_name: string;
  feature_type: FeatureType;
  status: DriftStatus;
  psi_score: number | null;
  ks_stat: number | null;
  ks_pvalue: number | null;
  wasserstein_dist: number | null;
  chi2_stat: number | null;
  chi2_pvalue: number | null;
  reference_size: number;
  current_size: number;
  missing_rate: number | null;
  out_of_range_rate: number | null;
}

export interface DriftResponse {
  model_id: string;
  window_start: string;
  window_end: string;
  sample_count: number;
  overall_status: DriftStatus;
  reports: FeatureDrift[];
  features_without_reference: string[];
}

export interface HistoryPoint {
  window_start: string;
  window_end: string;
  evaluated_at: string;
  status: DriftStatus;
  psi_score: number | null;
  ks_stat: number | null;
  ks_pvalue: number | null;
  wasserstein_dist: number | null;
  chi2_stat: number | null;
  chi2_pvalue: number | null;
  missing_rate: number | null;
  out_of_range_rate: number | null;
  current_size: number;
}

export interface FeatureHistory {
  feature_name: string;
  feature_type: FeatureType;
  points: HistoryPoint[];
}

export interface HistoryResponse {
  model_id: string;
  since: string;
  series: FeatureHistory[];
}

export interface NumericBin {
  index: number;
  lower: number;
  upper: number;
  reference_count: number;
  reference_fraction: number;
  current_count: number;
  current_fraction: number | null;
}

export interface CategoryBin {
  category: string;
  reference_count: number;
  reference_fraction: number;
  current_count: number;
  current_fraction: number | null;
  unseen_in_reference: boolean;
}

export interface DistributionResponse {
  model_id: string;
  feature_name: string;
  feature_type: FeatureType;
  window_start: string;
  window_end: string;
  reference_size: number;
  current_size: number;
  reference_missing_rate: number;
  current_missing_rate: number | null;
  bins: NumericBin[] | null;
  current_below_reference_range: number | null;
  current_above_reference_range: number | null;
  categories: CategoryBin[] | null;
}

export interface Alert {
  id: number;
  model_id: string;
  feature_name: string;
  severity: "warning" | "drift";
  state: AlertState;
  message: string;
  details: Record<string, unknown>;
  window_end: string;
  occurrences: number;
  created_at: string;
  last_seen_at: string;
  acknowledged_at: string | null;
  resolved_at: string | null;
  webhook_status: WebhookStatus;
  webhook_attempts: number;
  webhook_last_error: string | null;
  webhook_delivered_at: string | null;
}
