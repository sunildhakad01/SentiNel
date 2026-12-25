import { ChallengeTable } from '@/components/Events'
import { PageTitle, RequireRun } from '@/components/Run'
import { Empty, Metric, MetricStrip, Notice, Panel, Table } from '@/components/ui'
import { REPO, useServer, useServerModels } from '@/lib/data'
import { num } from '@/lib/utils'

const STEPS = [
  ['A trigger', 'Confirmed drift, or the regular schedule. A raw detector alarm is not enough.'],
  ['Guards', 'Enough new labels, enough frauds, and a cooldown since the last attempt.'],
  ['A challenger', 'Trained on recent labelled payments; the newest ones are held out and never trained on.'],
  ['The comparison', 'Both models score the held-out payments. The challenger needs a PR-AUC gain of at least 0.02 without costing more than 5% extra.'],
  ['The result', 'Promotion only on a pass. Otherwise the champion stays and the reasons are recorded.'],
]

export default function Retraining() {
  const server = useServer()
  const remote = useServerModels(!!server.data)
  return (
    <>
      <PageTitle title="Retraining Centre">Retraining is a contest, not a routine: a new model has to beat the current one on data neither has seen.</PageTitle>
      <div className="grid gap-5">
        <RequireRun>
          {(s) => (
            <div className="grid gap-5">
              <MetricStrip>
                <Metric label="Challengers trained" value={num(s.challenges.length)} />
                <Metric label="Promoted" value={num(s.promotions)} />
                <Metric label="Rejected" value={num(s.challenges.length - s.promotions)} detail="Rejection protects the champion" />
                <Metric label="Current champion" value={<span className="text-base break-all">{s.champion}</span>} />
              </MetricStrip>
              <Panel title="Champion against challenger" note="Every evaluation in this run, newest first."><ChallengeTable challenges={s.challenges} warmup={s.warmup} /></Panel>
            </div>
          )}
        </RequireRun>
        <Panel title="How a model earns promotion">
          <ol className="grid gap-x-6 gap-y-4 md:grid-cols-5">
            {STEPS.map(([t, d], i) => <li key={t} className="border-t-2 border-accent/60 pt-3"><h3 className="text-sm font-semibold">{i + 1}. {t}</h3><p className="mt-1 text-[13px] text-muted">{d}</p></li>)}
          </ol>
        </Panel>
        <Panel title="Shared model" note="The published champion is retrained by a GitHub Actions workflow, never by visitors.">
          {remote.data?.retraining_jobs.length
            ? <Table caption="Retraining jobs" head={['Job', 'Trigger', 'Reason', 'Status', 'Requested']}>{remote.data.retraining_jobs.map((j) => <tr key={j.id}><td>{j.id}</td><td>{j.trigger}</td><td>{j.reason}</td><td>{j.status}</td><td>{j.created_at.slice(0, 16).replace('T', ' ')}</td></tr>)}</Table>
            : <Empty>{remote.data ? 'No retraining has been requested on the server.' : <>No server is connected, so there are no server jobs to show. Workflow runs are public on <a className="text-accent underline" href={`${REPO}/actions/workflows/retrain.yml`}>GitHub</a>.</>}</Empty>}
        </Panel>
        <Notice><p>In the recorded benchmark, retraining alone recovered less than online learning did. See the ablation study in Experiment Analytics.</p></Notice>
      </div>
    </>
  )
}
