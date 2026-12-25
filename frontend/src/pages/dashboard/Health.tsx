import type { ReactNode } from 'react'
import { PageTitle } from '@/components/Run'
import { Badge, Button, Metric, MetricStrip, Panel, Table, type Tone } from '@/components/ui'
import { engine, useEngine } from '@/engine/store'
import { serverConfigured } from '@/engine/transports'
import { API_DOCS, useBenchmark, useRegistry, useServer, useServerOverview, useTraining } from '@/lib/data'
import { num, words } from '@/lib/utils'

function Service({ name, state, tone, children }: { name: string; state: string; tone: Tone; children: ReactNode }) {
  return <li className="grid gap-1 py-3 first:pt-0 last:pb-0 sm:grid-cols-[13rem_9rem_1fr] sm:items-baseline sm:gap-4"><span className="font-medium">{name}</span><span><Badge tone={tone}>{state}</Badge></span><span className="text-[13px] text-muted">{children}</span></li>
}

export default function Health() {
  const s = useEngine()
  const server = useServer()
  const overview = useServerOverview(!!server.data)
  const benchmark = useBenchmark()
  const registry = useRegistry()
  const training = useTraining()
  const champion = training.data?.models[training.data.selected]
  const e8 = benchmark.data?.scenarios.none.E8
  const engineState: [string, Tone] = s.phase === 'error' ? ['failed', 'critical'] : s.phase === 'idle' ? ['not started', 'neutral'] : s.phase === 'loading' ? ['starting', 'warning'] : ['operational', 'positive']
  return (
    <>
      <PageTitle title="System Health">What is running right now, and what was measured rather than assumed.</PageTitle>
      <div className="grid gap-5">
        <Panel title="Services" action={serverConfigured && <Button size="sm" variant="outline" disabled={server.isFetching} onClick={() => server.refetch()}>Check again</Button>}>
          <ul className="divide-y text-sm">
            <Service name="Static site and results" state={benchmark.error || registry.error ? 'degraded' : benchmark.data && registry.data ? 'operational' : 'checking'} tone={benchmark.error || registry.error ? 'critical' : benchmark.data ? 'positive' : 'neutral'}>Static files that work without any server.</Service>
            <Service name="In-browser engine" state={engineState[0]} tone={engineState[1]}>{s.phase === 'error' ? s.message : 'Python, XGBoost and River in WebAssembly on this device.'} {s.phase === 'error' && <button type="button" className="text-accent underline" onClick={() => engine.start()}>Restart</button>}</Service>
            {!serverConfigured
              ? <Service name="API server" state="not connected" tone="neutral">This deployment was built without an API address. Runs use the browser engine; shared server data is unavailable.</Service>
              : <>
                  <Service name="API server" state={server.data ? 'operational' : server.isFetching ? 'waking up' : 'unavailable'} tone={server.data ? 'positive' : server.isFetching ? 'warning' : 'critical'}>{server.data ? <>Champion {server.data.champion}, {server.data.active_simulations} of {server.data.simulation_slots} simulations active. <a href={API_DOCS!} className="text-accent underline">API reference</a></> : server.isFetching ? 'Free servers sleep when nobody uses them. Waking takes about a minute.' : 'No answer after several attempts. Runs in this browser still work.'}</Service>
                  <Service name="Database" state={server.data ? (server.data.database === 'ok' ? 'operational' : 'degraded') : 'unknown'} tone={server.data?.database === 'ok' ? 'positive' : server.data ? 'critical' : 'neutral'}>{server.data ? `${server.data.database_engine}, last model checkpoint ${server.data.last_checkpoint?.slice(0, 16).replace('T', ' ') ?? 'not yet written'}` : 'Reported by the API server.'}</Service>
                </>}
          </ul>
        </Panel>
        {overview.data && <Panel title="Shared stream on the server">{overview.data.transactions ? <MetricStrip><Metric label="Transactions stored" value={num(overview.data.transactions)} />{Object.entries(overview.data.decisions).map(([k, v]) => <Metric key={k} label={words(k)} value={num(v)} />)}</MetricStrip> : <p className="text-sm text-muted">Nothing has been ingested yet. Only administrators can write to the shared stream.</p>}</Panel>}
        <Panel title="This run" note="Measured on your device, features and both systems included.">
          <MetricStrip>
            <Metric label="Processing speed" value={s.throughput ? `${num(s.throughput)}/s` : '–'} detail="while working, learning included" />
            <Metric label="Scoring time per payment" value={s.snapshot?.scoring_us_per_tx ? `${num(s.snapshot.scoring_us_per_tx / 1000, 2)} ms` : '–'} detail="median, in batches of 25" />
            <Metric label="Raw detector alarms" value={s.snapshot ? num(Object.values(s.snapshot.raw_alarms).reduce((a, b) => a + b, 0)) : '–'} />
            <Metric label="Labels waiting" value={s.snapshot ? num(s.snapshot.pending_labels) : '–'} />
          </MetricStrip>
        </Panel>
        {benchmark.data && champion && e8 && (
          <Panel title="Operational benchmark" note="Recorded in a Linux container with one thread per run. Your device and free servers will differ.">
            <Table caption="Operational benchmark" head={['Measurement', 'Result']}>
              <tr><td>Champion, single prediction, P50 / P95</td><td>{num(champion.latency.p50_ms, 2)} / {num(champion.latency.p95_ms, 2)} ms</td></tr>
              <tr><td>Champion training time</td><td>{num(champion.train_seconds, 2)} s</td></tr>
              {champion.size_kb && <tr><td>Champion artifact</td><td>{num(champion.size_kb)} KB</td></tr>}
              <tr><td>Hybrid system, scoring per payment in batches</td><td>{num(e8.score_us_per_tx.mean)} µs</td></tr>
              <tr><td>Peak memory of a benchmark process</td><td>{num(benchmark.data.meta.peak_rss_mb)} MB</td></tr>
              <tr><td>Complete benchmark, wall time</td><td>{num(Object.values(benchmark.data.meta.wall_seconds).reduce((a, b) => a + b, 0) / 60, 1)} min</td></tr>
            </Table>
          </Panel>
        )}
      </div>
    </>
  )
}
