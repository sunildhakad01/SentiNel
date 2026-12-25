import { PageTitle } from '@/components/Run'
import { Badge, Metric, MetricStrip, Notice, Panel, Skeleton, Table } from '@/components/ui'
import { useEngine } from '@/engine/store'
import { useRegistry, useServer, useServerModels, useTraining } from '@/lib/data'
import { money, num, pct, words } from '@/lib/utils'

const COMPONENTS: Record<string, [string, string]> = {
  champion: ['Champion', 'Gradient-boosted trees, replaced only by a better challenger'],
  arf: ['Adaptive Random Forest', 'Online; replaces its own trees when their error drifts'],
  logistic: ['Online logistic regression', 'Online; fastest to react, simplest boundary'],
}

export default function Models() {
  const { snapshot: s } = useEngine()
  const registry = useRegistry()
  const training = useTraining()
  const server = useServer()
  const remote = useServerModels(!!server.data)
  const champion = registry.data?.find((r) => r.state === 'champion')
  return (
    <>
      <PageTitle title="Model Registry">Each model carries a version, a checksum, its training data and its test results. Only one can be champion.</PageTitle>
      <div className="grid gap-5">
        {registry.error && <Notice tone="critical">{registry.error.message}</Notice>}
        {!champion && !registry.error && <Skeleton className="h-56" />}
        {champion && (
          <Panel title={champion.version} note={`Trained ${champion.trained_at.slice(0, 10)} on ${champion.dataset_version} (simulated)`} action={<Badge tone="accent">published champion</Badge>}>
            <MetricStrip className="mb-5">
              <Metric label="PR-AUC on unseen test period" value={num(champion.metrics.pr_auc, 3)} />
              <Metric label="Recall at 1% false positives" value={pct(champion.metrics.recall_at_1pct_fpr)} />
              <Metric label="Precision at the chosen threshold" value={pct(champion.metrics.precision)} detail={`recall ${pct(champion.metrics.recall)}`} />
              <Metric label="Calibration error" value={num(champion.metrics.ece, 4)} detail={`Brier score ${num(champion.metrics.brier, 4)}`} />
            </MetricStrip>
            <p className="text-[13px] text-muted">SHA-256 <code className="break-all">{champion.checksum}</code></p>
            <details className="mt-3 text-sm"><summary className="text-accent">Hyperparameters</summary>
              <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4 [&_dt]:text-[13px] [&_dt]:text-muted">{Object.entries(champion.hyperparameters).map(([k, v]) => <div key={k}><dt>{words(k)}</dt><dd>{typeof v === 'number' ? num(v, Number.isInteger(v) ? 0 : 3) : v}</dd></div>)}</dl>
            </details>
          </Panel>
        )}
        <Panel title="Models in this run" note={s ? 'Weights shift with recent loss; they add up to 100%.' : undefined}>
          {s ? (
            <div className="grid gap-5 md:grid-cols-2">
              <Table caption="Blend weights" head={['Component', 'Weight now']}>
                {Object.entries(s.blend).map(([k, w]) => <tr key={k}><td><span className="font-medium">{COMPONENTS[k]?.[0] ?? words(k)}</span><span className="block text-muted">{k === 'champion' ? s.champion : COMPONENTS[k]?.[1]}</span></td><td>{pct(w)}</td></tr>)}
              </Table>
              <Table caption="Versions in this run" head={['Version', 'State', 'From']}>
                <tr><td>xgb-synthetic-v1</td><td>{s.champion === 'xgb-synthetic-v1' ? <Badge tone="accent">champion</Badge> : <Badge>archived</Badge>}</td><td>start</td></tr>
                {s.challenges.map((c) => <tr key={c.challenger}><td>{c.challenger}</td><td>{!c.accepted ? <Badge>rejected</Badge> : c.challenger === s.champion ? <Badge tone="accent">champion</Badge> : <Badge>archived</Badge>}</td><td>{num(c.sample - s.warmup)}</td></tr>)}
              </Table>
            </div>
          ) : <p className="text-sm text-muted">Start a run to see how SentiNel weighs the champion against its online learners.</p>}
        </Panel>
        {training.data && (
          <Panel title="Candidates for the first champion" note="Same features, same chronological split, and a final test period that played no part in the choice.">
            <Table caption="Model comparison" head={['Model', 'PR-AUC', 'ROC-AUC', 'Recall', 'Precision', 'MCC', 'Simulated cost', 'Latency P50 / P95']}>
              {Object.entries(training.data.models).sort((a, b) => b[1].test.pr_auc - a[1].test.pr_auc).map(([name, m]) => (
                <tr key={name} className={name === training.data.selected ? 'font-medium' : ''}>
                  <td className="whitespace-nowrap">{name} {name === training.data.selected && <Badge tone="accent">selected</Badge>}</td>
                  <td>{num(m.test.pr_auc, 3)}</td><td>{num(m.test.roc_auc, 3)}</td><td>{pct(m.test.recall)}</td><td>{pct(m.test.precision)}</td><td>{num(m.test.mcc, 3)}</td><td>{money(m.test.total_cost)}</td><td className="whitespace-nowrap">{num(m.latency.p50_ms, 2)} / {num(m.latency.p95_ms, 2)} ms</td>
                </tr>
              ))}
            </Table>
            <p className="mt-3 text-[13px] text-muted">The model was selected on an earlier period than the one shown, so another model can lead on a single test metric.</p>
          </Panel>
        )}
        {remote.data && (
          <Panel title="Server registry" note="Promotion and rollback need an administrator key and are not available here.">
            <Table caption="Server deployments" head={['Version', 'Action', 'Reason', 'When']}>{remote.data.deployments.map((d) => <tr key={d.created_at + d.action}><td>{d.model_version}</td><td>{d.action}</td><td>{d.reason}</td><td>{d.created_at.slice(0, 16).replace('T', ' ')}</td></tr>)}</Table>
          </Panel>
        )}
      </div>
    </>
  )
}
