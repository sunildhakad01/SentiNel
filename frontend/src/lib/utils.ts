import { type ClassValue, clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs))

const missing = '–'
const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export const num = (v: unknown, digits = 0) =>
  isNumber(v) ? v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }) : missing
export const pct = (v: unknown, digits = 1) => (isNumber(v) ? `${num(v * 100, digits)}%` : missing)
export const money = (v: unknown, digits = 0) => (isNumber(v) ? `${v < 0 ? '−' : ''}$${num(Math.abs(v), digits)}` : missing)
export const compact = (v: number) => (Math.abs(v) >= 10_000 ? `${num(v / 1000)}K` : num(v))
/** Simulated clock time, always shown in UTC because the stream has no real location. */
export const clock = (ts: number) =>
  new Date(ts * 1000).toLocaleString('en-GB', { timeZone: 'UTC', day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' })
export const words = (key: string) => key.replace(/[_-]/g, ' ').replace(/^./, (c) => c.toUpperCase())

export const FEATURE_LABELS: Record<string, string> = {
  amount_log: 'Amount', sum_24h_log: 'Amount spent in 24 hours', merchant_count_24h_log: 'Merchant volume in 24 hours', is_night: 'Night-time', is_weekend: 'Weekend', cat_transfer: 'Money transfer', history_log: 'Customer history length', prediction_score: 'Model score', amount_ratio: 'Amount vs. customer average', amount_z: 'Amount deviation',
  count_1h: 'Transactions in the last hour', count_24h: 'Transactions in 24 hours', geo_distance_log: 'Distance from last location',
  is_online: 'Online payment', merchant_fraud_rate: 'Merchant fraud rate',
  secs_since_prev_log: 'Time since last transaction', new_device: 'New device', cat_digital: 'Digital goods or gaming',
  cat_high_value: 'High-value goods', hour_sin: 'Time of day (sin)', hour_cos: 'Time of day (cos)',
}
export const featureLabel = (f: string) => FEATURE_LABELS[f] ?? words(f)

export const EVENT_LABELS: Record<string, string> = {
  suspected_concept_drift: 'Suspected concept drift',
  performance_degradation: 'Performance degradation',
  prior_probability_drift: 'Fraud prevalence change',
  covariate_drift: 'Covariate drift',
  prediction_drift: 'Prediction drift',
}
export const eventLabel = (k: string) => EVENT_LABELS[k] ?? words(k)
