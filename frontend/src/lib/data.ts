import { useQuery } from '@tanstack/react-query'
import { API_URL, api, backoff } from '@/engine/api'
import { serverConfigured } from '@/engine/transports'
import type { Benchmark, RegistryRecord } from './types'

const file = <T,>(name: string) => async () => {
  const r = await fetch(new URL(`data/${name}.json`, document.baseURI))
  if (!r.ok) throw new Error(`Published results could not be loaded (HTTP ${r.status}).`)
  return (await r.json()) as T
}
const published = { staleTime: Number.POSITIVE_INFINITY }
export const useBenchmark = () => useQuery({ queryKey: ['benchmark'], queryFn: file<Benchmark>('benchmark'), ...published })
export const useRegistry = () => useQuery({
  queryKey: ['registry'], ...published,
  queryFn: async () => Object.values((await file<{ models: Record<string, RegistryRecord> }>('registry')()).models),
})

export interface HoldoutMetrics { pr_auc: number; roc_auc: number; recall_at_1pct_fpr: number; precision: number; recall: number; f1: number; mcc: number; brier: number; ece: number; total_cost: number }
export interface Training {
  generated_at: string; dataset: string; fraud_rate: number; selected: string
  models: Record<string, { test: HoldoutMetrics; train_seconds: number; latency: { p50_ms: number; p95_ms: number }; size_kb?: number }>
}
export const useTraining = () => useQuery({ queryKey: ['training'], queryFn: file<Training>('training'), ...published })
export interface Ulb { rows: number; fraud_rate: number; split: string; test_rows: number; test_frauds: number; models: Record<string, Record<string, number>> }
export const useUlb = () => useQuery({ queryKey: ['ulb'], queryFn: file<Ulb>('ulb'), ...published })

export interface Ready { ready: boolean; database: string; database_engine: string; champion: string; online_model: string; online_state: string; last_checkpoint: string | null; active_simulations: number; simulation_slots: number }
/** One check per visit, with backoff during a cold start. Deliberately no polling: it would keep a sleeping free instance awake. */
export const useServer = () => useQuery({
  queryKey: ['ready'], enabled: serverConfigured, staleTime: 5 * 60_000, retry: 6, retryDelay: (n) => backoff(n, 2000),
  queryFn: async () => ({ ...(await api<Ready>('/ready')), checked: Date.now() }),
})
export interface ServerOverview { transactions: number; decisions: Record<string, number>; [key: string]: unknown }
export const useServerOverview = (on: boolean) => useQuery({ queryKey: ['overview'], enabled: on, staleTime: 60_000, queryFn: () => api<ServerOverview>('/api/v1/analytics/overview') })
export interface ServerModels { models: RegistryRecord[]; deployments: { model_version: string; action: string; reason: string; created_at: string }[]; retraining_jobs: { id: number; trigger: string; reason: string; status: string; created_at: string }[] }
export const useServerModels = (on: boolean) => useQuery({ queryKey: ['models'], enabled: on, staleTime: 60_000, queryFn: () => api<ServerModels>('/api/v1/models') })

export const SCENARIOS: Record<string, { label: string; description: string }> = {
  none: { label: 'No drift', description: 'Stable control: fraud keeps its pattern for the whole run.' },
  sudden: { label: 'Sudden concept drift', description: 'Fraudsters switch tactics at once, and old warning signs become ordinary behaviour.' },
  gradual: { label: 'Gradual concept drift', description: 'Old and new tactics overlap while the new ones take over.' },
  incremental: { label: 'Incremental concept drift', description: 'One tactic slowly morphs into another.' },
  recurring: { label: 'Recurring concept drift', description: 'Two tactics alternate, so earlier knowledge becomes useful again.' },
  prior: { label: 'Prevalence shift', description: 'Fraud becomes several times as common, without a new pattern.' },
  covariate: { label: 'Covariate drift', description: 'Customers behave differently, but what makes a payment fraudulent stays the same.' },
}
export const REPO = 'https://github.com/sunildhakad01/SentiNel'
export const API_DOCS = serverConfigured ? `${API_URL}/docs` : null
