import { useMemo, useState } from 'react'
import { BarChartView, ChartOrTable, LineChartView } from '@/components/Chart'
import { EventList, detectorLabel, signalLabel } from '@/components/Events'
import { PageTitle, RequireRun, eventPosition, runMarkers } from '@/components/Run'
import { Badge, Empty, Metric, MetricStrip, Notice, Panel, Segmented, SeverityBadge, Table } from '@/components/ui'
import { useEngine } from '@/engine/store'
import { SCENARIOS, useBenchmark } from '@/lib/data'
import type { DriftEvent, FeatureDrift, Snapshot, Truth } from '@/lib/types'
import { compact, eventLabel, featureLabel, num, pct, words } from '@/lib/utils'
import { pair } from './CommandCentre'

const SEVERITY = { low: 1, medium: 2, high: 3, critical: 4 }

function Timeline({ s, truth, selected, onSelect }: { s: Snapshot; truth: Truth | null; selected?: number; onSelect(e: DriftEvent): void }) {
  const at = (n: number) => `${(n / s.total) * 100}%`
  return (
    <div className="pt-1 pb-6">
      <div className="relative h-28 border-b border-l">
        {[1, 2, 3, 4].map((level) => <div key={level} className="absolute inset-x-0 border-t border-line" style={{ bottom: `${level * 22}%` }}><span className="absolute -top-4 left-1.5 text-[11px] text-muted">{Object.keys(SEVERITY)[level - 1]}</span></div>)}
        <div className="absolute inset-y-0 left-0 bg-accent-soft" style={{ width: at(s.processed) }} />
        {truth?.onsets.map((n) => <div key={n} className="absolute inset-y-0 border-l-2 border-dashed border-critical" style={{ left: at(n) }}><span className="absolute top-0 left-1.5 text-[11px] whitespace-nowrap text-muted">actual drift</span></div>)}
        {s.events.map((e) => (
          <button key={e.id} type="button" onClick={() => onSelect(e)} title={`${eventLabel(e.kind)}, ${e.severity}`} aria-label={`${eventLabel(e.kind)} after ${num(eventPosition(e, s))} transactions, severity ${e.severity}`}
            className="absolute bottom-0 w-6 -translate-x-1/2" style={{ left: at(eventPosition(e, s)), height: `${SEVERITY[e.severity] * 22}%` }}>
            <span className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-line-strong" />
            <span className="absolute top-0 left-1/2 size-3 -translate-1/2 rounded-full ring-2 ring-surface" style={{ background: selected === e.id ? 'var(--signal)' : SEVERITY[e.severity] > 2 ? 'var(--critical)' : SEVERITY[e.severity] === 2 ? 'var(--warning)' : 'var(--muted)' }} />
          </button>
        ))}
        <span className="absolute -bottom-5 left-0 text-[11px] text-muted">0</span><span className="absolute right-0 -bottom-5 text-[11px] text-muted">{num(s.total)} transactions</span>
      </div>
    </div>
  )
}

function EventDetail({ e, s }: { e: DriftEvent; s: Snapshot }) {
  const agreeing = Array.isArray(e.details.agreeing_detectors) ? (e.details.agreeing_detectors as string[]).map(detectorLabel).join(', ') : null
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-3 [&_dt]:text-[13px] [&_dt]:text-muted">
      <div><dt>Kind</dt><dd>{eventLabel(e.kind)}</dd></div>
      <div><dt>Severity</dt><dd><SeverityBadge severity={e.severity} /></dd></div>
      <div><dt>Position</dt><dd>after {num(eventPosition(e, s))} transactions</dd></div>
      <div><dt>Detector</dt><dd>{detectorLabel(e.detector)}</dd></div>
      <div><dt>Signal</dt><dd>{words(signalLabel(e.signal))}{e.labelled ? ', needs labels' : ', needs no labels'}</dd></div>
      <div><dt>Magnitude</dt><dd>{num(e.magnitude, 2)}</dd></div>
      <div><dt>Reference mean</dt><dd>{num(e.reference_mean, 4)} <span className="text-muted">(n = {num(e.reference_size)})</span></dd></div>
      <div><dt>Current mean</dt><dd>{num(e.current_mean, 4)} <span className="text-muted">(n = {num(e.current_size)})</span></dd></div>
      <div><dt>Response</dt><dd>{words(e.action)}</dd></div>
      {agreeing && <div className="col-span-full"><dt>Detectors in agreement</dt><dd>{agreeing}</dd></div>}
    </dl>
  )
}

const LEVEL_TONE = { stable: 'neutral', moderate: 'warning', major: 'critical' } as const
function Distributions({ features }: { features: FeatureDrift[] }) {
  const sorted = useMemo(() => [...features].sort((a, b) => b.psi - a.psi), [features])
  const [name, setName] = useState<string>()
  const f = features.find((x) => x.feature === name) ?? sorted[0]
  if (!f) return <Empty>Distributions appear after two full comparison windows, about 5,000 payments into the run.</Empty>
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <Table caption="Drift statistics per feature" className="max-h-96 overflow-y-auto" head={['Feature', 'PSI', 'KS', 'Level']}>
        {sorted.map((x) => (
          <tr key={x.feature} className={x === f ? 'bg-raised' : ''}>
            <td><button type="button" aria-pressed={x === f} onClick={() => setName(x.feature)} className="text-left underline decoration-current/40 underline-offset-4 hover:decoration-current">{featureLabel(x.feature)}</button></td>
            <td>{num(x.psi, 3)}</td><td>{num(x.ks, 3)}</td><td><Badge tone={LEVEL_TONE[x.level]}>{x.level}</Badge></td>
          </tr>
        ))}
      </Table>
      <div>
        <h3 className="mb-1 text-sm font-semibold">{featureLabel(f.feature)}</h3>
        <p className="mb-3 text-[13px] text-muted">Share of payments per band · Jensen–Shannon {num(f.js, 3)} · Wasserstein {num(f.wasserstein, 3)}</p>
        <BarChartView label={`Reference and current distribution of ${featureLabel(f.feature)}`} className="h-64" format={(v) => pct(v, 0)} categories={f.reference.map((_, i) => num(f.edges[i], f.edges[f.edges.length - 1] - f.edges[0] < 4 ? 2 : 1))}
          series={[{ name: 'Reference window', color: '--s4', data: f.reference }, { name: 'Current window', color: '--s3', data: f.current }]} />
      </div>
    </div>
  )
}

function Verdict({ s, truth }: { s: Snapshot; truth: Truth | null }) {
  if (!truth) return <p className="text-sm text-muted">Whether, when and how the data really changed stays hidden until the run ends, from the detectors and from you.</p>
  const d = truth.detection
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-4 md:grid-cols-4">
      <Metric label="What really happened" value={<span className="text-base">{SCENARIOS[truth.scenario].label}</span>} detail={truth.onsets.length ? `after ${truth.onsets.map((n) => num(n)).join(', ')}` : 'no change'} />
      <Metric label="Changes detected" value={d.onsets ? `${d.detected} of ${d.onsets}` : 'none to find'} detail={d.onsets && !d.detected ? 'The detectors missed it' : undefined} />
      <Metric label="Detection delay" value={d.mean_delay === null ? '–' : num(d.mean_delay)} detail="transactions, label delay included" />
      <Metric label="False alarms" value={num(d.false_alarms)} detail={`in ${num(s.total)} transactions`} />
    </dl>
  )
}

function Comparison() {
  const { data } = useBenchmark()
  const [scenario, setScenario] = useState('sudden')
  if (!data) return null
  const rows = Object.entries(data.detectors[scenario] ?? {})
  const name = (k: string) => k === 'sentinel (combined)' ? 'SentiNel, all signals' : k === 'fraud_miss (all)' ? 'All detectors, one signal' : detectorLabel(k.replace('+confirm', '')) + (k.endsWith('+confirm') ? ' with confirmation test' : '')
  return (
    <Panel title="Detector comparison" note={`Recorded benchmark, ${data.meta.seeds.length} held-out seeds of ${num(data.meta.transactions)} transactions. Not from this run.`}
      action={<Segmented label="Scenario" value={scenario} onChange={setScenario} options={Object.keys(data.detectors).map((k) => [k, words(k)] as const)} />}>
      <Table caption="Detector comparison" head={['Detector', 'Changes found', 'Mean delay (transactions)', 'False alarms per 10,000']}>
        {rows.map(([k, d]) => <tr key={k} className={k.startsWith('sentinel') ? 'font-medium' : ''}><td>{name(k)}</td><td>{d.onsets ? `${d.detected} of ${d.onsets}` : 'nothing to find'}</td><td>{num(d.mean_delay)}</td><td>{num(d.false_alarms_per_10k, 2)}</td></tr>)}
      </Table>
    </Panel>
  )
}

export default function Drift() {
  const { series, truth, features } = useEngine()
  const [metric, setMetric] = useState<'pr_auc' | 'recall'>('pr_auc')
  const [id, setId] = useState<number>()
  return (
    <>
      <PageTitle title="Drift Observatory">Detectors watch model errors, scores and inputs. An alarm counts only after a separate statistical test confirms it.</PageTitle>
      <div className="grid gap-5">
        <RequireRun>
          {(s) => {
            const event = s.events.find((e) => e.id === id) ?? s.events.at(-1)
            const raw = Object.values(s.raw_alarms).reduce((a, b) => a + b, 0)
            return (
              <div className="grid gap-5">
                <MetricStrip>
                  <Metric label="Confirmed events" value={num(s.events.length)} detail={`from ${num(raw)} raw detector alarms`} />
                  <Metric label="Rolling PR-AUC now" value={num(series.at(-1)?.adaptive_pr_auc, 3)} detail={`Frozen model: ${num(series.at(-1)?.static_pr_auc, 3)}`} />
                  <Metric label="Weight on online models" value={pct(series.at(-1)?.online_weight, 0)} detail="Shifts towards whatever predicts best" />
                  <Metric label="Payments flagged" value={pct(series.at(-1)?.flag_rate)} detail="over the last 1,000" />
                </MetricStrip>
                <Panel title="Severity timeline" note="Select a marker to inspect the event.">
                  <Timeline s={s} truth={truth} selected={event?.id} onSelect={(e) => setId(e.id)} />
                  {event ? <EventDetail e={event} s={s} /> : <Empty>No drift confirmed so far.</Empty>}
                </Panel>
                <Panel title="Against the hidden truth"><Verdict s={s} truth={truth} /></Panel>
                <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,3fr)]">
                  <Panel title="Degradation and recovery" note="Over the last 2,000 labelled payments." action={<Segmented label="Metric" value={metric} onChange={setMetric} options={[['pr_auc', 'PR-AUC'], ['recall', 'Recall']]} />}>
                    <LineChartView label="Model performance over time" series={pair(series, metric)} marks={runMarkers(s, truth?.onsets)} min={0} max={1} xMax={s.total} className="h-72" format={(v) => num(v, 2)} />
                  </Panel>
                  <Panel title="Event log"><div className="max-h-80 overflow-y-auto"><EventList snapshot={s} onSelect={(e) => setId(e.id)} selected={event?.id} /></div></Panel>
                </div>
                <Panel title="Feature distributions" note="Reference window against the most recent one. Each covers whole days, so the daily rhythm does not look like drift."><Distributions features={features} /></Panel>
                <Panel title="Score and weight dynamics" note="Mean predicted fraud probability over the last 1,000 payments, and the share of the final score that comes from online models.">
                  <ChartOrTable
                    chart={<div className="grid gap-5 md:grid-cols-2">
                      <div><h3 className="mb-2 text-[13px] text-muted">Mean fraud score</h3><LineChartView label="Mean fraud score" series={[{ name: 'Mean score', color: '--s1', data: series.map((p) => [p.n, p.mean_score]) }]} format={(v) => pct(v, 1)} min={0} xMax={s.total} className="h-48" /></div>
                      <div><h3 className="mb-2 text-[13px] text-muted">Weight of online models</h3><LineChartView label="Weight of online models" series={[{ name: 'Online weight', color: '--s1', data: series.map((p) => [p.n, p.online_weight]) }]} format={(v) => pct(v, 0)} min={0} max={1} xMax={s.total} className="h-48" area /></div>
                    </div>}
                    table={<Table caption="Score and weight over time" className="max-h-72 overflow-y-auto" head={['Transactions', 'Mean score', 'Online weight', 'Flag rate']}>{series.map((p) => <tr key={p.n}><td>{compact(p.n)}</td><td>{pct(p.mean_score, 2)}</td><td>{pct(p.online_weight, 0)}</td><td>{pct(p.flag_rate)}</td></tr>)}</Table>} />
                </Panel>
              </div>
            )
          }}
        </RequireRun>
        <Comparison />
        <Notice><p>An alarm on inputs or scores is evidence of change, not proof of concept drift. Only labelled outcomes can show that the relationship between payments and fraud has changed.</p></Notice>
      </div>
    </>
  )
}
