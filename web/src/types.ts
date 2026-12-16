export type ThemeMode = 'light' | 'dark';
export type GeneratorName = 'real_only' | 'gaussian_copula' | 'ctgan' | 'tvae' | 'smote';
export type ClassifierName = 'logistic_regression' | 'random_forest' | 'xgboost';
export type MetricKey = 'f1' | 'pr_auc' | 'roc_auc';

export interface UtilityRecord {
  dataset: string;
  scarcity_level: number;
  generator: GeneratorName;
  synthetic_ratio: number;
  classifier: ClassifierName;
  n_real: number;
  n_synth: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  f1_delta: number;
}

export interface FidelityRecord {
  dataset: string;
  scarcity_level: number;
  generator: Exclude<GeneratorName, 'real_only'>;
  synthetic_ratio: number;
  mean_ks_stat: number;
  mean_norm_wasserstein: number;
  mean_cat_tvd: number;
  corr_matrix_mae: number;
}

export interface PrivacyRecord {
  dataset: string;
  scarcity_level: number;
  generator: Exclude<GeneratorName, 'real_only'>;
  synthetic_ratio: number;
  invalid_record_rate: number;
  synth_internal_dup_rate: number;
  exact_real_match_rate: number;
  dcr_train_median: number;
  dcr_test_median: number;
  dcr_train_to_test_ratio: number;
}

export interface SummaryResponse {
  results_ready: boolean;
  dataset?: string;
  total_runs?: number;
  best_overall?: Partial<UtilityRecord>;
  fidelity_by_generator?: Array<{
    generator: Exclude<GeneratorName, 'real_only'>;
    mean_ks_stat: number;
    mean_norm_wasserstein: number;
    mean_cat_tvd: number;
    corr_matrix_mae: number;
  }>;
  privacy_by_generator?: Array<{
    generator: Exclude<GeneratorName, 'real_only'>;
    invalid_record_rate: number;
    synth_internal_dup_rate: number;
    exact_real_match_rate: number;
    dcr_train_to_test_ratio: number;
  }>;
}

export interface SyntheticPreviewResponse {
  file: string;
  total_rows: number;
  columns: string[];
  rows: Array<Record<string, string | number | null>>;
}

export interface ExperimentJobStatus {
  job_id: string;
  status: 'running' | 'completed' | 'failed';
  n_real?: number;
  n_synth?: number;
  baseline?: { f1: number; pr_auc: number; roc_auc: number };
  augmented?: { f1: number; pr_auc: number; roc_auc: number; f1_delta: number };
  fidelity?: { mean_ks_stat: number };
  privacy?: { dcr_train_to_test_ratio: number };
  error?: string;
}

export interface TestJobStatus {
  job_id: string;
  status: 'running' | 'completed' | 'failed';
  returncode?: number;
  duration_s?: number;
  output?: string;
  error?: string;
}

export interface PiiFlaggedColumn {
  column: string;
  pii_type: string;
  confidence: string;
  sample_match_rate: number;
  recommended_action: 'drop' | 'mask' | 'keep';
}

export interface StudioUploadResponse {
  upload_id: string;
  filename: string;
  n_rows: number;
  n_cols: number;
  columns: string[];
  binary_candidates: string[];
  default_target: string;
  pii_scan?: {
    pii_detected: boolean;
    pii_count: number;
    flagged_columns: PiiFlaggedColumn[];
  };
  preview_rows: Array<Record<string, string | number | null>>;
}

export interface StudioGeneratorResult {
  generator: Exclude<GeneratorName, 'real_only'>;
  n_synth: number;
  download_url: string;
  utility: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    pr_auc: number;
    f1_delta: number;
  };
  fidelity: {
    mean_ks_stat: number;
    mean_norm_wasserstein: number;
    corr_matrix_mae: number;
  };
  privacy: {
    invalid_record_rate: number;
    synth_internal_dup_rate: number;
    exact_real_match_rate: number;
    dcr_train_median: number;
    dcr_test_median: number;
    dcr_train_to_test_ratio: number;
  };
  safety: {
    safe: boolean;
    label: string;
    reasons: string[];
  };
  distribution: {
    feature: string | null;
    bins: string[];
    real_density: number[];
    synth_density: number[];
  };
  columns: string[];
  preview_rows: Array<Record<string, string | number | null>>;
}

export interface StudioJobStatus {
  job_id: string;
  status: 'running' | 'completed' | 'failed';
  n_real?: number;
  n_test?: number;
  baseline?: {
    accuracy: number;
    f1: number;
    roc_auc: number;
    pr_auc: number;
  };
  progress: Record<string, 'pending' | 'running' | 'completed'>;
  logs?: string[];
  results: Record<string, StudioGeneratorResult>;
  error?: string;
}
