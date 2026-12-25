import { useState } from 'react'
import { BarChartView, ChartOrTable, LineChartView, type Marker, type Series } from '@/components/Chart'
import { PageTitle } from '@/components/Run'
import { Badge, Notice, Panel, Segmented, Select, Skeleton, Table } from '@/components/ui'
import { SCENARIOS, useBenchmark, useUlb } from '@/lib/data'
import type { Benchmark, RunSummary } from '@/lib/types'
import { compact, money, num, pct } from '@/lib/utils'

const METRICS = {
  pr_auc_post: ['PR-AUC after the change', (v: number) => num(v, 3), true], pr_auc: ['PR-AUC, whole run', (v: number) => num(v, 3), true],
  recall: ['Recall', (v: number) => pct(v), true], precision: ['Precision', (v: number) => pct(v), true], f1: ['F1', (v: number) => num(v, 3), true], mcc: ['MCC', (v: number) => num(v, 3), true],
  roc_auc: ['ROC-AUC', (v: number) => num(v, 3), true], balanced_accuracy: ['Balanced accuracy', (v: number) => pct(v), true], brier: ['Brier score', (v: number) => num(v, 4), false], ece: ['Calibration error', (v: number) => num(v, 4), false],
  total_cost: ['Simulated total cost', (v: number) => money(v), false], fraud_loss: ['Simulated fraud losses', (v: number) => money(v), false],
  score_us_per_tx: ['Scoring time per payment (µs)', (v: number) => num(v, 0), false], learn_seconds: ['Training and learning time (s)', (v: number) => num(v, 1), false],
} as const
type Metric = keyof typeof METRICS
const COMPARED = [['E8', '--s1', false], ['E3', '--s2', true], ['E4', '--s3', false], ['E5', '--s4', false], ['E7', '--s5', false]] as const
const ABLATIONS: Record<string, string> = {
  full: 'Complete system', no_online_learning: 'No online learning', no_drift_detection: 'No drift detection (scheduled retraining only)', no_retraining: 'No retraining',
  no_imbalance_handling: 'No imbalance handling', no_threshold_adaptation: 'Fixed thresholds', no_calibration: 'No calibration',
}
const best = (rows: [string, RunSummary][], m: Metric) => {
  const sorted = [...rows].sort((a, b) => (a[1][m].mean - b[1][m].mean) * (METRICS[m][2] ? -1 : 1))
  return sorted[0]?.[0]
}

function ScenarioComparison({ data, scenario }: { data: Benchmark; scenario: string }) {
  const [metric, setMetric] = useState<Metric>('pr_auc_post')
  const [label, format, higher] = METRICS[metric]
  const rows = Object.entries(data.scenarios[scenario])
  const winner = best(rows, metric)
  return (
    <Panel title={label} note={`Mean over ${data.meta.seeds.length} held-out seeds. ${higher ? 'Higher' : 'Lower'} is better.${scenario === 'none' ? ' Without drift, "after the change" is the second half of the run.' : ''}`}
      action={<Select label="Metric" className="w-60" value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>{Object.entries(METRICS).map(([k, [l]]) => <option key={k} value={k}>{l}</option>)}</Select>}>
      <ChartOrTable
        chart={<BarChartView horizontal className="h-80" label={`${label} by model`} format={format} categories={rows.map(([k]) => data.meta.experiments[k])} series={[{ name: label, color: '--s1', data: rows.map(([, r]) => r[metric]?.mean ?? null) }]} />}
        table={<Table caption={`${label} by model`} head={['Experiment', 'Model', 'Mean', 'Standard deviation']}>
          {rows.map(([k, r]) => <tr key={k} className={k === winner ? 'font-medium' : ''}><td>{k}</td><td>{data.meta.experiments[k]} {k === winner && <Badge tone="accent">best mean</Badge>}</td><td>{format(r[metric].mean)}</td><td>{format(r[metric].std)}</td></tr>)}
        </Table>} />
    </Panel>
  )
}

function Traces({ data, scenario }: { data: Benchmark; scenario: string }) {
  const t = data.traces[scenario]
  const [model, setModel] = useState('E8')
  const curve = t.curves[model]
  const performance: Series[] = COMPARED.map(([k, color, dashed]) => ({ name: data.meta.experiments[k], color, dashed, data: t.curves[k].x.map((x, i) => [x, t.curves[k].rolling_pr_auc[i]]) }))
  const step = (t.n - t.start) / t.curves.E8.cumulative_cost.length
  const cost: Series[] = COMPARED.map(([k, color, dashed]) => ({ name: data.meta.experiments[k], color, dashed, data: t.curves[k].cumulative_cost.map((c, i) => [t.start + (i + 1) * step, c]) }))
  const marks: Marker[] = t.onsets.map((x) => ({ x, label: 'Actual drift', tone: 'critical' as const }))
  const { tp, fp, fn, tn } = curve.confusion
  return (
    <>
      <div className="grid gap-5 xl:grid-cols-2">
        <Panel title="Degradation and recovery" note={`Rolling PR-AUC over 2,500 payments, seed ${t.seed}.`}><LineChartView className="h-72" label="Rolling PR-AUC by model" series={performance} marks={marks} min={0} max={1} format={(v) => num(v, 2)} /></Panel>
        <Panel title="Cumulative simulated cost" note={`Same run, seed ${t.seed}.`}><LineChartView className="h-72" label="Cumulative simulated cost by model" series={cost} marks={marks} format={(v) => `$${compact(v)}`} /></Panel>
      </div>
      <Panel title="One model in detail" note={`Seed ${t.seed}, all payments after the first ${num(t.start)}.`} action={<Select label="Model" className="w-64" value={model} onChange={(e) => setModel(e.target.value)}>{Object.entries(data.meta.experiments).map(([k, v]) => <option key={k} value={k}>{k}: {v}</option>)}</Select>}>
        <div className="grid gap-6 lg:grid-cols-3">
          <div><h3 className="mb-2 text-[13px] text-muted">Precision by recall, after the change</h3><LineChartView label="Precision-recall curve" series={[{ name: 'Precision', color: '--s1', data: curve.pr.recall.map((r, i) => [r, curve.pr.precision[i]] as [number, number]).sort((a, b) => a[0] - b[0]) }]} min={0} max={1} xMax={1} format={(v) => num(v, 2)} xFormat={(v) => num(v, 1)} xName="Recall" /></div>
          <div><h3 className="mb-2 text-[13px] text-muted">Observed fraud rate by predicted probability</h3><LineChartView label="Calibration curve" series={[{ name: 'Model', color: '--s1', data: curve.calibration.predicted.map((p, i) => [p, curve.calibration.observed[i]]) }, { name: 'Perfect calibration', color: '--muted', dashed: true, data: [[0, 0], [Math.max(...curve.calibration.predicted), Math.max(...curve.calibration.predicted)]] }]} min={0} format={(v) => num(v, 2)} xFormat={(v) => num(v, 2)} xName="Predicted" /></div>
          <div>
            <h3 className="mb-2 text-[13px] text-muted">Decisions at the operating threshold</h3>
            <table className="w-full text-center text-sm [&_td]:border [&_td]:p-4 [&_th]:p-2 [&_th]:text-[13px] [&_th]:font-medium [&_th]:text-muted">
              <caption className="sr-only">Confusion matrix</caption>
              <thead><tr><td className="border-0!" /><th scope="col">Flagged</th><th scope="col">Approved</th></tr></thead>
              <tbody>
                <tr><th scope="row">Fraud</th><td className="bg-accent-soft font-display text-xl font-semibold">{num(tp)}</td><td className="font-display text-xl font-semibold">{num(fn)}</td></tr>
                <tr><th scope="row">Legitimate</th><td className="font-display text-xl font-semibold">{num(fp)}</td><td className="bg-accent-soft font-display text-xl font-semibold">{num(tn)}</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </Panel>
    </>
  )
}

function Ablation({ data }: { data: Benchmark }) {
  const [scenario, setScenario] = useState('sudden')
  const rows = data.ablation[scenario]
  const full = rows.full
  const delta = (v: number, digits = 3) => `${v >= 0 ? '+' : '−'}${num(Math.abs(v), digits)}`
  return (
    <Panel title="Ablation: what each part contributes" note="The complete system with one part removed at a time." action={<Segmented label="Scenario" value={scenario} onChange={setScenario} options={Object.keys(data.ablation).map((k) => [k, SCENARIOS[k].label.replace(' concept drift', '')] as const)} />}>
      <Table caption="Ablation study" head={['Variant', 'PR-AUC after the change', 'Difference', 'Simulated cost', 'Difference']}>
        {Object.entries(rows).map(([k, r]) => <tr key={k} className={k === 'full' ? 'font-medium' : ''}><td>{ABLATIONS[k]}</td><td>{num(r.pr_auc_post.mean, 3)} <span className="font-normal text-muted">± {num(r.pr_auc_post.std, 3)}</span></td><td>{k === 'full' ? '' : delta(r.pr_auc_post.mean - full.pr_auc_post.mean)}</td><td>{money(r.total_cost.mean)}</td><td>{k === 'full' ? '' : `${r.total_cost.mean >= full.total_cost.mean ? '+' : '−'}${money(Math.abs(r.total_cost.mean - full.total_cost.mean))}`}</td></tr>)}
      </Table>
      <p className="mt-3 max-w-3xl text-[13px] text-muted">Online learning carries most of the benefit. Removing explicit drift detection changes the results by less than the variation between seeds: its value here is knowing that and when something changed, not better scores.</p>
    </Panel>
  )
}

export default function Experiments() {
  const { data, error } = useBenchmark()
  const ulb = useUlb()
  const [scenario, setScenario] = useState('sudden')
  return (
    <>
      <PageTitle title="Experiment Analytics">Recorded results of a reproducible benchmark on simulated payments. The seeds were not used during development.</PageTitle>
      {error && <Notice tone="critical">{error.message}</Notice>}
      {!data && !error && <Skeleton className="h-96" />}
      {data && (
        <div className="grid gap-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <Select label="Drift scenario" className="w-72" value={scenario} onChange={(e) => setScenario(e.target.value)}>{Object.keys(data.scenarios).map((k) => <option key={k} value={k}>{SCENARIOS[k].label}</option>)}</Select>
            <p className="text-[13px] text-muted">Seeds {data.meta.seeds.join(', ')} · {num(data.meta.transactions)} payments each · labels {data.meta.base_label_delay_hours} h late · {data.meta.generated_at.slice(0, 10)}</p>
          </div>
          <ScenarioComparison data={data} scenario={scenario} />
          <Traces key={scenario} data={data} scenario={scenario} />
          <Ablation data={data} />
          <Panel title="When labels arrive late" note="Sudden concept drift. PR-AUC after the change, by average label delay.">
            <Table caption="Effect of label delay" head={['Model', ...Object.keys(data.label_delay).flatMap((h) => (h === '24' ? ['6 h', '24 h'] : [h === '0' ? 'No delay' : `${h} h`]))]}>
              {Object.keys(data.label_delay['0']).map((k) => <tr key={k}><td>{data.meta.experiments[k]}</td>{Object.keys(data.label_delay).flatMap((h) => [...(h === '24' ? [<td key="6">{num(data.scenarios.sudden[k].pr_auc_post.mean, 3)}</td>] : []), <td key={h}>{num(data.label_delay[h][k].pr_auc_post.mean, 3)}</td>])}</tr>)}
            </Table>
          </Panel>
          {ulb.data && (
            <Panel title="Check on real card payments" note={`ULB credit card dataset, ${num(ulb.data.rows)} real and anonymised payments, ${pct(ulb.data.fraud_rate, 2)} fraud, split by time.`}>
              <Table caption="Results on the ULB dataset" head={['Model', 'PR-AUC', 'ROC-AUC', 'Recall at 0.1% false positives']}>
                {Object.entries(ulb.data.models).map(([k, m]) => <tr key={k}><td>{k}</td><td>{num(m.pr_auc, 3)}</td><td>{num(m.roc_auc, 3)}</td><td>{pct(m['recall_at_0.1pct_fpr'])}</td></tr>)}
              </Table>
              <p className="mt-3 max-w-3xl text-[13px] text-muted">The test period holds only {num(ulb.data.test_frauds)} frauds over less than a day, so small differences mean little. The dataset covers two days and has no customer identifiers: it cannot show concept drift, and the simulated results above are not evidence about real fraud.</p>
            </Panel>
          )}
        </div>
      )}
    </>
  )
}
