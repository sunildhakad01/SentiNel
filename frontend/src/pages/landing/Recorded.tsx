import { useMemo, useState } from 'react'
import { LineChartView, type Marker, type Series } from '@/components/Chart'
import { Segmented, Skeleton, Slider } from '@/components/ui'
import { useBenchmark } from '@/lib/data'
import type { Benchmark, RunSummary } from '@/lib/types'
import { eventLabel, money, num } from '@/lib/utils'

/** A recorded benchmark run that visitors can scrub through. No engine, no download. */
export function RecordedRun() {
  const { data, error } = useBenchmark()
  const [scenario, setScenario] = useState<'sudden' | 'incremental' | 'recurring'>('sudden')
  const [progress, setProgress] = useState(1)
  const t = data?.traces[scenario]
  const until = t ? t.start + progress * (t.n - t.start) : 0
  const { series, marks, latest } = useMemo(() => {
    if (!t) return { series: [], marks: [], latest: null }
    const of = (k: string) => t.curves[k].x.map((x, i) => [x, t.curves[k].rolling_pr_auc[i]] as [number, number | null]).filter(([x]) => x <= until)
    const series: Series[] = [{ name: 'SentiNel', color: '--s1', data: of('E8') }, { name: 'Frozen XGBoost', color: '--s2', dashed: true, data: of('E3') }]
    const marks: Marker[] = [
      ...t.onsets.map((x) => ({ x, label: 'Fraud changes', tone: 'critical' as const })),
      ...t.log.filter((c) => c.accepted).map((c) => ({ x: c.sample, label: 'New champion', tone: 'signal' as const })),
    ].filter((m) => m.x <= until)
    const event = [...t.events].reverse().find((e) => e.sample <= until)
    return { series, marks, latest: { adaptive: series[0].data.at(-1)?.[1], frozen: series[1].data.at(-1)?.[1], event } }
  }, [t, until])
  if (error) return <p className="text-sm text-muted">The recorded run could not be loaded.</p>
  if (!t || !latest) return <Skeleton className="h-96" />
  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented label="Recorded scenario" value={scenario} onChange={setScenario} options={[['sudden', 'Sudden change'], ['incremental', 'Slow morphing'], ['recurring', 'Returning tactics']]} />
        <p className="text-[13px] text-muted">Recorded benchmark run on simulated payments, seed {t.seed}</p>
      </div>
      <LineChartView label="Rolling PR-AUC of SentiNel and a frozen model" className="h-80" series={series} marks={marks} min={0} max={1} xMax={t.n} format={(v) => num(v, 2)} xName="Payments processed" />
      <Slider label="Move through the run" value={progress} min={0.1} max={1} step={0.01} display={`${num(until)} payments`} onChange={setProgress} />
      <p aria-live="polite" className="text-sm text-muted">
        At this point PR-AUC is <strong className="text-ink">{num(latest.adaptive, 2)}</strong> for SentiNel and <strong className="text-ink">{num(latest.frozen, 2)}</strong> for the frozen model.
        {latest.event && <> Latest confirmed event: {eventLabel(latest.event.kind).toLowerCase()} after {num(latest.event.sample)} payments.</>}
      </p>
    </div>
  )
}

const concept = ['sudden', 'gradual', 'incremental', 'recurring'] as const
const LABEL = { sudden: 'Sudden', gradual: 'Gradual', incremental: 'Incremental', recurring: 'Recurring' }
/** Every statement here is computed from the published benchmark file, so it cannot drift from the data. */
export function findings(data: Benchmark) {
  const value = (s: string, e: string, m: string) => (data.scenarios[s][e] as RunSummary)[m].mean
  const cheapest = concept.map((s) => ({ s, best: Object.keys(data.scenarios[s]).sort((a, b) => value(s, a, 'total_cost') - value(s, b, 'total_cost'))[0] }))
  return {
    rows: concept.map((s) => ({ scenario: LABEL[s], frozen: value(s, 'E3', 'pr_auc_post'), periodic: value(s, 'E4', 'pr_auc_post'), logistic: value(s, 'E5', 'pr_auc_post'), hybrid: value(s, 'E8', 'pr_auc_post'), hybridCost: value(s, 'E8', 'total_cost'), periodicCost: value(s, 'E4', 'total_cost') })),
    costLosses: cheapest.filter((c) => c.best !== 'E8').map((c) => LABEL[c.s].toLowerCase()),
    noDrift: value('none', 'E8', 'pr_auc') - value('none', 'E3', 'pr_auc'),
    ablation: { full: data.ablation.sudden.full.pr_auc_post.mean, noOnline: data.ablation.sudden.no_online_learning.pr_auc_post.mean, noDetection: data.ablation.sudden.no_drift_detection.pr_auc_post.mean },
  }
}

export function Findings() {
  const { data } = useBenchmark()
  if (!data) return <Skeleton className="h-72" />
  const f = findings(data)
  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] lg:gap-12">
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Results after concept drift">
        <table className="w-full min-w-[520px] text-left text-sm [&_td]:border-t [&_td]:py-3 [&_td]:pr-4 [&_th]:pr-4 [&_th]:pb-3 [&_th]:font-medium [&_th]:text-muted">
          <caption className="pb-4 text-left text-[13px] text-muted">PR-AUC after fraud changed. Mean of {data.meta.seeds.length} held-out simulations; best value per row in bold.</caption>
          <thead><tr><th scope="col">Change</th><th scope="col">Frozen XGBoost</th><th scope="col">Regular retraining</th><th scope="col">Online logistic regression</th><th scope="col">SentiNel</th></tr></thead>
          <tbody>{f.rows.map((r) => {
            const values = [r.frozen, r.periodic, r.logistic, r.hybrid]
            const top = Math.max(...values)
            return <tr key={r.scenario}><th scope="row" className="border-t py-3 text-ink!">{r.scenario}</th>{values.map((v, i) => <td key={i} className={v === top ? 'font-bold' : 'text-muted'}>{num(v, 2)}</td>)}</tr>
          })}</tbody>
        </table>
      </div>
      <ul className="grid content-start gap-5 text-[15px]">
        <li><strong className="block">Learning from every label matters most.</strong><span className="text-muted">Without online learners, PR-AUC after a sudden change falls from {num(f.ablation.full, 2)} to {num(f.ablation.noOnline, 2)}.</span></li>
        <li><strong className="block">Explicit drift detection did not raise scores.</strong><span className="text-muted">Retraining on a schedule reached {num(f.ablation.noDetection, 2)}, within the noise. Detection tells people what changed and when.</span></li>
        <li><strong className="block">SentiNel is not always the cheapest.</strong><span className="text-muted">{f.costLosses.length ? `With ${f.costLosses.join(' and ')} drift, another system had lower simulated costs.` : 'It had the lowest mean simulated cost under every concept drift here.'}{' '}For sudden drift it cost {money(f.rows[0].hybridCost)}, against {money(f.rows[0].periodicCost)} with regular retraining.</span></li>
      </ul>
    </div>
  )
}
