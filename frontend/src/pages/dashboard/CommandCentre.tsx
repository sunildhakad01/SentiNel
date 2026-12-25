import { Link } from 'react-router-dom'
import { LineChartView, type Series } from '@/components/Chart'
import { EventList } from '@/components/Events'
import { PageTitle, RequireRun, runMarkers } from '@/components/Run'
import { Metric, MetricStrip, Panel } from '@/components/ui'
import { useEngine } from '@/engine/store'
import type { SeriesPoint } from '@/lib/types'
import { compact, money, num, pct } from '@/lib/utils'

export const pair = (series: SeriesPoint[], metric: 'pr_auc' | 'recall' | 'cost'): Series[] => [
  { name: 'Adaptive SentiNel', color: '--s1', data: series.map((p) => [p.n, p[`adaptive_${metric}`]]) },
  { name: 'Frozen model', color: '--s2', dashed: true, data: series.map((p) => [p.n, p[`static_${metric}`]]) },
]

export default function CommandCentre() {
  const { series, truth } = useEngine()
  return (
    <>
      <PageTitle title="Command Centre">One stream of simulated payments, scored twice: by a model frozen before launch, and by SentiNel, which learns from verified labels as they arrive.</PageTitle>
      <RequireRun>
        {(s) => {
          const saved = s.static && s.adaptive ? s.static.total_cost - s.adaptive.total_cost : null
          return (
            <div className="grid gap-5">
              <MetricStrip>
                <Metric label="Payments flagged" value={num(s.alerts)} detail={`${num(s.blocked)} blocked, ${num(s.reviewed)} sent to review`} />
                <Metric label="Fraud recall, adaptive" value={pct(s.adaptive?.recall)} detail={`Frozen model: ${pct(s.static?.recall)}`} />
                <Metric label="PR-AUC, adaptive" value={num(s.adaptive?.pr_auc, 3)} detail={`Frozen model: ${num(s.static?.pr_auc, 3)}`} />
                <Metric label="Simulated cost vs. frozen model" value={saved === null ? '–' : saved >= 0 ? `${money(saved)} lower` : `${money(-saved)} higher`} detail={`${num(s.confirmed_frauds)} frauds confirmed so far`} />
              </MetricStrip>
              <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,3fr)]">
                <Panel title="Detection quality over the last 2,000 labelled payments" note="Rolling PR-AUC. Vertical lines mark confirmed drift and model changes.">
                  <LineChartView label="Rolling PR-AUC of the adaptive and the frozen model" series={pair(series, 'pr_auc')} marks={runMarkers(s, truth?.onsets)} min={0} max={1} xMax={s.total} className="h-80" format={(v) => num(v, 2)} xName="Transactions" />
                </Panel>
                <Panel title="Confirmed drift" note={`${num(s.events.length)} events, ${num(s.promotions)} model promotions`} action={<Link to="/app/drift" className="text-[13px] text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current">Drift Observatory</Link>}>
                  <EventList snapshot={s} limit={5} />
                </Panel>
              </div>
              <div className="grid gap-5 xl:grid-cols-2">
                <Panel title="Cumulative simulated cost" note="Fraud losses, wrong declines and reviews. One run depends on a few large payments; the benchmark averages five.">
                  <LineChartView label="Cumulative simulated cost" series={pair(series, 'cost')} xMax={s.total} format={(v) => `$${compact(v)}`} />
                </Panel>
                <Panel title="Label feedback" note="Verified outcomes reach the models only after an investigation delay.">
                  <dl className="grid grid-cols-2 gap-x-6 gap-y-5 pt-1">
                    <Metric label="Labels learned" value={num(s.feedback.labels)} />
                    <Metric label="Still under investigation" value={num(s.pending_labels)} />
                    <Metric label="Corrected later" value={num(s.feedback.corrected)} detail="Corrections never train a model twice" />
                    <Metric label="Current champion" value={<span className="text-base break-all">{s.champion}</span>} detail={Object.entries(s.blend).map(([k, w]) => `${k === 'arf' ? 'forest' : k} ${pct(w, 0)}`).join(', ')} />
                  </dl>
                </Panel>
              </div>
            </div>
          )
        }}
      </RequireRun>
    </>
  )
}
