/**
 * Typed FastAPI client for ChainWatch backend.
 * Uses Vite's `/api` proxy in dev (or `VITE_API_BASE_URL` when configured).
 */

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '/api';

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export interface HealthResponse {
  status: 'ok';
  version: string;
  mode: 'full_live' | 'demo_pack';
  live_inference_available: boolean;
  n_test_transactions: number;
  n_test_edges: number;
  n_models: number;
  default_model: string;
  default_threshold: number;
}

export interface LeaderboardRow {
  model: string;
  family: string;
  val_pr_auc: number;
  val_threshold: number;
  pr_auc_mean: number;
  pr_auc_std: number;
  pr_auc_point: number;
  pr_auc_ci_low: number;
  pr_auc_ci_high: number;
  illicit_f1_mean: number;
  illicit_f1_std: number;
  illicit_f1_point: number;
  illicit_f1_ci_low: number;
  illicit_f1_ci_high: number;
  precision_point: number;
  recall_point: number;
  mcc_point: number;
  roc_auc_point: number;
  ece: number;
  pre_shutdown_pr_auc_mean: number;
  post_shutdown_pr_auc_mean: number;
  per_step_pr_auc_std: number;
  train_seconds: number;
  infer_ms_per_10k: number;
}

export interface OverviewResponse {
  api_mode: 'full_live' | 'demo_pack';
  live_inference_available: boolean;
  dataset: {
    name: string;
    n_nodes: number;
    n_edges: number;
    n_time_steps: number;
    n_local_features: number;
    n_agg_features: number;
    n_illicit: number;
    n_licit: number;
    n_unknown: number;
    illicit_rate_all: number;
    illicit_rate_labelled: number;
    test_steps: [number, number];
    test_nodes_total: number;
    test_edges_total: number;
    test_labelled: number;
    test_illicit: number;
  };
  headline_models: {
    overall_best: LeaderboardRow;
    best_hybrid: LeaderboardRow;
    best_pure_gnn: LeaderboardRow;
  };
  leaderboard_preview: LeaderboardRow[];
  drift_highlight: {
    shutdown_step: number;
    static_pr_auc: number;
    static_post43_pr_auc: number;
    best_adaptive_strategy: string;
    adaptive_pr_auc: number;
    adaptive_post43_pr_auc: number;
  };
  shap_highlight: {
    local_share: number;
    agg_share: number;
    top_features: Array<{
      feature: string;
      group: 'local' | 'agg';
      mean_abs_shap: number;
    }>;
  };
}

export interface TimestepSummary {
  time_step: number;
  n_nodes: number;
  n_labelled: number;
  n_illicit: number;
  illicit_rate_labelled: number;
  is_shutdown_regime: boolean;
  local_mean_psi: number;
  agg_mean_psi: number;
  all_mean_psi: number;
  embedding_mean_ks: number;
  static_pr_auc: number;
  static_illicit_f1: number;
  adaptive_pr_auc: number;
  flagged_count_default: number;
}

export type TxFilterMode = 'all' | 'flagged' | 'illicit' | 'missed' | 'false_alarm';

export interface TransactionRow {
  txId: number;
  time_step: number;
  label: number;
  label_text: 'illicit' | 'licit' | 'unknown';
  risk_score: number;
  flagged: boolean;
  outcome: 'tp' | 'fp' | 'fn' | 'tn' | 'unknown';
  in_degree: number;
  out_degree: number;
  total_degree: number;
  nbr_illicit_count: number;
  nbr_licit_count: number;
  model_votes_flagged: number;
  total_models: number;
}

export interface TimestepTransactionsResponse {
  stats: {
    time_step: number;
    model: string;
    threshold: number;
    n_total: number;
    n_labelled: number;
    n_illicit: number;
    n_flagged_total: number;
    n_flagged_labelled: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
    precision: number;
    recall: number;
    illicit_f1: number;
  };
  filter: TxFilterMode;
  total_matching: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: TransactionRow[];
}

export interface ShapContributor {
  feature: string;
  group: 'local' | 'agg';
  shap_value: number;
}

export interface TransactionDetailResponse {
  txId: number;
  time_step: number;
  label: number;
  label_text: 'illicit' | 'licit' | 'unknown';
  primary_model: string;
  risk_score: number;
  threshold: number;
  flagged: boolean;
  outcome: 'tp' | 'fp' | 'fn' | 'tn' | 'unknown';
  in_degree: number;
  out_degree: number;
  total_degree: number;
  nbr_illicit_count: number;
  nbr_licit_count: number;
  model_votes: Array<{
    model: string;
    family: string;
    risk_score: number;
    threshold: number;
    flagged: boolean;
  }>;
  shap_source: 'node_exact' | 'global_fallback';
  shap_contributors: ShapContributor[];
}

export interface NeighborsResponse {
  center_txId: number;
  time_step: number;
  hops: number;
  n_nodes: number;
  n_edges: number;
  truncated: boolean;
  nodes: Array<{
    txId: number;
    label: number;
    label_text: 'illicit' | 'licit' | 'unknown';
    risk_score: number;
    hop: number;
    degree: number;
    is_center: boolean;
  }>;
  edges: Array<{
    source: number;
    target: number;
  }>;
}

export interface ModelsListResponse {
  n_trials_per_model: number;
  eval_seeds: number[];
  default_model: string;
  default_threshold: number;
  ensemble_weights: Record<string, number>;
  val_thresholds: Record<string, number>;
  leaderboard: LeaderboardRow[];
  paired_bootstrap_tests_top3: Array<{
    model_a: string;
    model_b: string;
    metric: string;
    score_a: number;
    score_b: number;
    diff_a_minus_b: number;
    ci_low: number;
    ci_high: number;
    p_value: number;
  }>;
}

export interface ModelCurvesResponse {
  model: string;
  family: string;
  val_threshold: number;
  ece: number;
  pr_curve: Array<{ recall: number; precision: number; threshold: number }>;
  reliability_bins: Array<{
    bin_lower: number;
    bin_upper: number;
    count: number;
    avg_confidence: number;
    empirical_positive_rate: number;
  }>;
  per_step: Array<{
    time_step: number;
    n_labelled: number;
    n_illicit: number;
    pr_auc: number;
    illicit_f1: number;
    precision: number;
    recall: number;
  }>;
}

export interface DriftResponse {
  label_delay_steps: number;
  shutdown_start_step: number;
  selected_sliding_k: number;
  psi_trigger_threshold: number;
  top_drifted_features_post43: Array<{
    feature: string;
    group: 'local' | 'agg';
    post43_mean_psi: number;
  }>;
  per_step_diagnostics: Array<{
    time_step: number;
    n_nodes: number;
    n_labelled: number;
    n_illicit: number;
    illicit_rate_labelled: number;
    all_mean_psi: number;
    local_mean_psi: number;
    agg_mean_psi: number;
    local_mean_ks: number;
    agg_mean_ks: number;
    embedding_mean_ks: number;
    embedding_l2_shift: number;
  }>;
  adaptation_summary: Array<{
    strategy: string;
    description: string;
    label_delay: number;
    n_retrains: number;
    retrain_steps: string;
    total_train_seconds: number;
    overall_pr_auc: number;
    overall_illicit_f1: number;
    overall_precision: number;
    overall_recall: number;
    overall_mcc: number;
    overall_ece: number;
    pre_shutdown_pr_auc_mean: number;
    post_shutdown_pr_auc_mean: number;
    post_shutdown_f1_mean: number;
  }>;
  adaptation_per_step: Record<
    string,
    Array<{
      time_step: number;
      pr_auc: number;
      illicit_f1: number;
      precision: number;
      recall: number;
    }>
  >;
}

export interface PredictResponse {
  live_inference_available: boolean;
  mode: 'full_live' | 'demo_pack';
  model: string;
  threshold: number;
  txId: number | null;
  risk_score: number | null;
  flagged: boolean | null;
  latency_ms: number | null;
  shap_contributors: ShapContributor[];
  message: string;
}

export const api = {
  health: () => fetchJson<HealthResponse>('/health'),
  overview: () => fetchJson<OverviewResponse>('/overview'),
  timesteps: () => fetchJson<TimestepSummary[]>('/timesteps'),
  timestepTransactions: (params: {
    step: number;
    model?: string;
    threshold?: number;
    filter: TxFilterMode;
    search?: string;
    page?: number;
    pageSize?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.model) qs.set('model', params.model);
    if (params.threshold !== undefined) qs.set('threshold', params.threshold.toFixed(3));
    qs.set('filter', params.filter);
    if (params.search) qs.set('search', params.search);
    qs.set('page', String(params.page ?? 1));
    qs.set('page_size', String(params.pageSize ?? 50));
    return fetchJson<TimestepTransactionsResponse>(
      `/timesteps/${params.step}/transactions?${qs.toString()}`,
    );
  },
  transactionDetail: (txId: number, model?: string) => {
    const qs = model ? `?model=${encodeURIComponent(model)}` : '';
    return fetchJson<TransactionDetailResponse>(`/transactions/${txId}${qs}`);
  },
  transactionNeighbors: (txId: number, hops = 2, maxNodes = 55, model?: string) => {
    const qs = new URLSearchParams({ hops: String(hops), max_nodes: String(maxNodes) });
    if (model) qs.set('model', model);
    return fetchJson<NeighborsResponse>(`/transactions/${txId}/neighbors?${qs.toString()}`);
  },
  models: () => fetchJson<ModelsListResponse>('/models'),
  modelCurves: (name: string) =>
    fetchJson<ModelCurvesResponse>(`/models/${encodeURIComponent(name)}/curves`),
  drift: () => fetchJson<DriftResponse>('/drift'),
  predict: (txId: number) =>
    fetchJson<PredictResponse>('/predict', {
      method: 'POST',
      body: JSON.stringify({ txId }),
    }),
};

export const MODEL_LABELS: Record<string, string> = {
  catboost: 'CatBoost',
  ensemble_diverse: 'Diverse Ensemble',
  lightgbm: 'LightGBM',
  xgboost: 'XGBoost',
  random_forest: 'Random Forest',
  hybrid_sage_xgb: 'Hybrid SAGE+XGB',
  scratch_gcn: 'ScratchGCN',
  scratch_gat: 'ScratchGAT',
  scratch_sage: 'ScratchGraphSAGE',
  mlp: 'PyTorch MLP',
  temporal_evolve_gcn_gru: 'EvolveGCN-GRU',
};
