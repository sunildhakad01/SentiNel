export type Scenario = 'none' | 'sudden' | 'gradual' | 'incremental' | 'recurring' | 'prior' | 'covariate'
export type StrategyKind = 'hybrid' | 'online_forest' | 'retrain_only'
export type Severity = 'low' | 'medium' | 'high' | 'critical'
export type Decision = 'approve' | 'review' | 'block'

export interface SessionConfig {
  n_transactions: number
  scenario: Scenario
  onset: number
  intensity: number
  fraud_rate: number
  label_delay_hours: number
  correction_rate: number
  strategy: StrategyKind
  sensitivity: number
  seed: number
}

export interface Performance {
  pr_auc: number | null
  recall: number | null
  precision: number | null
  false_positive_rate: number | null
  fraud_loss: number
  false_decline_cost: number
  review_cost: number
  total_cost: number
}

export interface SeriesPoint {
  n: number
  ts: number
  static_pr_auc: number | null
  adaptive_pr_auc: number | null
  static_recall: number | null
  adaptive_recall: number | null
  static_cost: number
  adaptive_cost: number
  mean_score: number | null
  flag_rate: number | null
  online_weight: number | null
}

export interface DriftEvent {
  id: number
  timestamp: number
  detector: string
  signal: string
  kind: string
  magnitude: number
  severity: Severity
  reference_mean: number
  current_mean: number
  reference_size: number
  current_size: number
  model_version: string
  labelled: boolean
  /** Absolute position in the stream, warm-up included. */
  sample: number
  action: string
  status: string
  details: Record<string, unknown>
}

export interface Challenge {
  type: string
  trigger: string
  sample: number
  ts: number
  champion: string
  challenger: string
  accepted: boolean
  reasons: string[]
  metrics: Record<string, number>
  trained_on: number
  holdout: number
}

export interface Transaction {
  transaction_id: string
  timestamp: number
  customer_id: string
  merchant_id: string
  merchant_category: string
  amount: number
  is_online: boolean
  device_id: string
  index: number
  fraud_probability: number
  static_probability: number
  risk_score: number
  decision: Decision
  static_decision: Decision
  model_version: string
  feedback: 'pending' | 'legitimate' | 'fraud'
}

export interface Snapshot {
  config: SessionConfig
  warmup: number
  injections: { n: number; scenario: Scenario; intensity: number }[]
  status: string
  processed: number
  total: number
  stream_time: number
  alerts: number
  blocked: number
  reviewed: number
  confirmed_frauds: number
  pending_labels: number
  feedback: { labels: number; corrected: number; duplicates: number; reviews: number }
  static: Performance | null
  adaptive: Performance | null
  no_system_cost: number | null
  scoring_us_per_tx: number | null
  champion: string
  policy: { review_threshold: number; block_threshold: number }
  static_policy: { review_threshold: number; block_threshold: number }
  blend: Record<string, number>
  series: SeriesPoint[]
  series_total: number
  risk_histogram: number[]
  events: DriftEvent[]
  raw_alarms: Record<string, number>
  challenges: Challenge[]
  promotions: number
  transactions: Transaction[]
  categories: { category: string; earlier: number; recent: number }[]
}

export interface Truth {
  scenario: Scenario
  is_concept_drift: boolean
  onsets: number[]
  expected_event_kinds: string[]
  detection: { onsets: number; detected: number; missed: number; mean_delay: number | null; false_alarms: number; false_alarms_per_10k: number }
}

export interface FeatureDrift {
  feature: string
  psi: number
  js: number
  wasserstein: number
  ks: number
  ks_p: number
  level: 'stable' | 'moderate' | 'major'
  edges: number[]
  reference: number[]
  current: number[]
}

export interface Contribution {
  feature: string
  description: string
  value: number
  contribution: number
}
export interface ModelExplanation {
  method: string
  model: string
  units: string
  probability: number
  contributions: Contribution[]
}
export interface Explanation {
  transaction: Transaction
  champion: ModelExplanation
  served: ModelExplanation
  note: string
}

/** Published files under public/data (see scripts/build_frontend_assets.py). */
export interface Stat { mean: number; std: number; better_seeds?: number; seeds?: number }
export interface Detection { onsets: number; detected: number; missed: number; mean_delay: number | null; false_alarms_per_10k: number }
export type RunSummary = Record<string, Stat> & {
  recovery: { seeds: number; degraded: number; recovered: number; mean_transactions: number | null; mean_trough: number | null }
  detection?: Detection
}
export interface TraceCurve {
  x: number[]
  rolling_pr_auc: (number | null)[]
  cumulative_cost: number[]
  pr: { recall: number[]; precision: number[]; threshold: number[] }
  calibration: { predicted: number[]; observed: number[]; count: number[] }
  confusion: { tp: number; fp: number; fn: number; tn: number }
}
export interface Benchmark {
  meta: {
    profile: string; transactions: number; seeds: number[]; intensity: number; base_label_delay_hours: number
    experiments: Record<string, string>; cost_model: Record<string, number>; generated_at: string
    wall_seconds: Record<string, number>; peak_rss_mb: number; python: string; river: string; xgboost: string
  }
  scenarios: Record<string, Record<string, RunSummary>>
  traces: Record<string, { curves: Record<string, TraceCurve>; events: DriftEvent[]; log: Challenge[]; onsets: number[]; start: number; n: number; seed: number }>
  label_delay: Record<string, Record<string, RunSummary>>
  ablation: Record<string, Record<string, RunSummary>>
  detectors: Record<string, Record<string, Detection>>
}
export interface RegistryRecord {
  version: string; kind: string; state: string; trained_at: string; dataset_version: string; feature_version: string
  checksum: string; hyperparameters: Record<string, number | string>; metrics: Record<string, number>
}
