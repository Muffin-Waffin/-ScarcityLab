export type ThemeMode = 'light' | 'dark';

export interface Project {
  id: string;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  dataset_count?: number;
  experiment_count?: number;
}

export interface Dataset {
  id: string;
  project_id: string;
  name: string;
  source_type: 'upload' | 'sample';
  description: string;
  created_at: string;
  latest_version_id?: string;
  latest_version_number?: number;
  row_count?: number;
  column_count?: number;
}

export interface SchemaColumn {
  name: string;
  inferred_type: string;
  confirmed_type: string;
  role: 'feature' | 'target' | 'identifier' | 'exclude';
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  examples: string[];
  pii_signal?: {
    column: string;
    pii_type: string;
    confidence: string;
    recommended_action: string;
  } | null;
}

export interface DatasetVersion {
  id: string;
  dataset_id: string;
  version_number: number;
  sha256: string;
  size_bytes: number;
  row_count: number;
  column_count: number;
  inferred_schema: SchemaColumn[];
  confirmed_schema: SchemaColumn[];
  profile: {
    overview: {
      row_count: number;
      column_count: number;
      type_counts: Record<string, number>;
      missing_cells: number;
      missing_pct: number;
      duplicate_rows: number;
      duplicate_pct: number;
      binary_candidates: string[];
      target_distribution?: {
        column: string;
        counts: Record<string, number>;
        imbalance_ratio: number;
      } | null;
      constant_columns: string[];
      near_constant_columns: string[];
      high_cardinality_columns: string[];
      likely_identifier_columns: string[];
    };
    distributions: {
      numeric: Array<{
        column: string;
        mean: number;
        std: number;
        min: number;
        median: number;
        max: number;
        bins: string[];
        counts: number[];
      }>;
      categorical: Array<{
        column: string;
        categories: string[];
        counts: number[];
        truncated: boolean;
      }>;
      correlation: { columns: string[]; matrix: number[][] };
    };
    quality: {
      missing_pct: number;
      duplicate_rows: number;
      constant_columns: string[];
      outlier_flags: Array<{ column: string; outlier_count: number; outlier_pct: number }>;
      rare_category_flags: Array<{ column: string; rare_level_count: number }>;
    };
  };
  pii_scan: {
    pii_detected: boolean;
    pii_count: number;
    flagged_columns: Array<{
      column: string;
      pii_type: string;
      confidence: string;
      recommended_action: string;
    }>;
  };
  pii_actions: Record<string, string>;
  created_at: string;
}

export interface Experiment {
  id: string;
  project_id: string;
  dataset_version_id: string;
  name: string;
  description: string;
  mode?: 'augmentation' | 'standalone';
  target_column: string;
  positive_class: string;
  configuration: {
    mode?: 'augmentation' | 'standalone';
    has_target?: boolean;
    requested_rows?: number | null;
    export_format?: 'csv' | 'parquet';
    excluded_columns: string[];
    scarcity_levels: number[];
    generators: string[];
    synthetic_ratios: number[];
    balancing_mode: string;
    classifiers: string[];
    repetitions: number;
    epochs: number;
    primary_metric: string;
    master_seed: number;
  };
  configuration_hash: string;
  status: string;
  project_name?: string;
  dataset_name?: string;
  dataset_version_number?: number;
  latest_run_id?: string;
  latest_run_status?: string;
  created_at: string;
}

export interface ExperimentRun {
  id: string;
  experiment_id: string;
  master_seed: number;
  protocol: Record<string, any>;
  software_versions: Record<string, string>;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED';
  progress_stage: string;
  is_demo: boolean;
  cancel_requested: boolean;
  started_at?: string;
  completed_at?: string;
  error_summary?: string;
  created_at: string;
}

export interface RunJob {
  id: string;
  run_id: string;
  scarcity_level: number;
  repetition_index: number;
  generator_name: string | null;
  synthetic_ratio: number | null;
  classifier_name: string;
  status: string;
  progress_stage: string;
  error_details_safe?: string;
}

export interface RunEvent {
  id: number;
  timestamp: string;
  level: string;
  stage: string;
  message_safe: string;
}

export interface RecommendationResult {
  primary_metric: string;
  thresholds: Record<string, number>;
  utility_verdict: 'PROMISING' | 'CAUTION' | 'DO NOT AUGMENT' | 'INSUFFICIENT EVIDENCE';
  utility_reasons: string[];
  quality_fidelity_status: string;
  quality_reasons: string[];
  privacy_risk_status: string;
  privacy_reasons: string[];
  recommended_strategy: any;
  all_strategies: any[];
  conclusion_narrative: string;
  is_demo: boolean;
}
