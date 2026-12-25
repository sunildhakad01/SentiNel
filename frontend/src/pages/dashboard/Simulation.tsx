import { Play, Zap } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { PageTitle } from '@/components/Run'
import { Button, Notice, Panel, Segmented, Select, Slider } from '@/components/ui'
import { DEFAULT_CONFIG, type Location, engine, useEngine } from '@/engine/store'
import { serverConfigured } from '@/engine/transports'
import { SCENARIOS, useServer } from '@/lib/data'
import type { Scenario, StrategyKind } from '@/lib/types'
import { num, pct } from '@/lib/utils'

const STRATEGIES: Record<StrategyKind, [string, string]> = {
  hybrid: ['Hybrid SentiNel', 'Champion, online forest and online logistic regression, blended by recent loss; drift detection and retraining.'],
  online_forest: ['Online forest only', 'One Adaptive Random Forest that learns from every label. No champion and no separate drift monitor.'],
  retrain_only: ['Retraining only', 'The champion with drift detection and retraining, without online learners.'],
}

function InjectDrift() {
  const s = useEngine()
  const [scenario, setScenario] = useState<Scenario>('sudden')
  const [result, setResult] = useState<{ ok: boolean; text: string }>()
  const active = s.phase === 'running' || s.phase === 'paused'
  const inject = async () => {
    try {
      const at = await engine.inject(scenario, 0.8)
      setResult({ ok: true, text: `${SCENARIOS[scenario].label} starts after ${num(at)} transactions. The detectors have not been told.` })
    } catch (e) {
      setResult({ ok: false, text: (e as Error).message })
    }
  }
  return (
    <Panel title="Change the world mid-run" note="Replaces all payments that have not happened yet. Already scored ones stay as they are.">
      <div className="flex flex-wrap items-end gap-3">
        <Select label="From now on" className="min-w-56" value={scenario} onChange={(e) => setScenario(e.target.value as Scenario)}>
          {Object.entries(SCENARIOS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
        </Select>
        <Button variant="outline" disabled={!active} onClick={inject}><Zap /> Inject now</Button>
      </div>
      <p role="status" className={`mt-3 text-[13px] ${result && !result.ok ? 'text-critical' : 'text-muted'}`}>{result?.text ?? (active ? '' : 'Available while a run is in progress.')}</p>
    </Panel>
  )
}

export default function Simulation() {
  const s = useEngine()
  const server = useServer()
  const navigate = useNavigate()
  const [config, setConfig] = useState({ ...DEFAULT_CONFIG, ...s.snapshot?.config })
  const [speed, setSpeed] = useState(s.speed)
  const [location, setLocation] = useState<Location>(s.location)
  const set = (patch: Partial<typeof config>) => setConfig((c) => ({ ...c, ...patch }))
  const hasDrift = config.scenario !== 'none'
  return (
    <>
      <PageTitle title="Simulation Lab">Design an attack, then watch the frozen and the adaptive system face the same stream. Runs are private and never touch the shared model.</PageTitle>
      <div className="grid gap-5 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <form className="grid gap-5" onSubmit={(e) => { e.preventDefault(); engine.start(config, speed, location); navigate('/app') }}>
          <Panel title="What changes">
            <fieldset className="grid gap-2 sm:grid-cols-2">
              <legend className="sr-only">Drift type</legend>
              {Object.entries(SCENARIOS).map(([k, v]) => (
                <label key={k} className="flex cursor-pointer items-start gap-3 rounded-md border p-3 has-checked:border-accent has-checked:bg-accent-soft has-focus-visible:outline-2 has-focus-visible:outline-signal">
                  <input type="radio" name="scenario" value={k} checked={config.scenario === k} onChange={() => set({ scenario: k as Scenario })} className="mt-1 accent-accent" />
                  <span><span className="block text-sm font-medium">{v.label}</span><span className="text-[13px] text-muted">{v.description}</span></span>
                </label>
              ))}
            </fieldset>
            {hasDrift && (
              <div className="mt-5 grid gap-5 sm:grid-cols-2">
                <Slider label="Starts after" value={config.onset} min={0.1} max={0.9} step={0.05} display={pct(config.onset, 0)} onChange={(onset) => set({ onset })} hint="Share of the run" />
                <Slider label="Intensity" value={config.intensity} min={0.2} max={1} step={0.1} display={pct(config.intensity, 0)} onChange={(intensity) => set({ intensity })} />
              </div>
            )}
          </Panel>
          <Panel title="Stream and labels">
            <div className="grid gap-5 sm:grid-cols-2">
              <Slider label="Length" value={config.n_transactions} min={3000} max={serverConfigured && location === 'server' ? 20_000 : 30_000} step={1000} display={`${num(config.n_transactions)} payments`} onChange={(n_transactions) => set({ n_transactions })} />
              <Slider label="Replay speed" value={speed} min={100} max={2000} step={100} display={`${num(speed)} per second`} onChange={setSpeed} hint="An upper limit; slower devices process fewer" />
              <Slider label="Fraud prevalence" value={config.fraud_rate} min={0.005} max={0.05} step={0.005} display={pct(config.fraud_rate)} onChange={(fraud_rate) => set({ fraud_rate })} />
              <Slider label="Label delay" value={config.label_delay_hours} min={0} max={72} step={6} display={config.label_delay_hours ? `${config.label_delay_hours} h` : 'none'} onChange={(label_delay_hours) => set({ label_delay_hours })} hint="Average time until a payment is verified" />
            </div>
          </Panel>
          <Panel title="Adaptive system">
            <Select label="Configuration" value={config.strategy} onChange={(e) => set({ strategy: e.target.value as StrategyKind })}>
              {Object.entries(STRATEGIES).map(([k, [label]]) => <option key={k} value={k}>{label}</option>)}
            </Select>
            <p className="mt-2 text-[13px] text-muted">{STRATEGIES[config.strategy][1]} It is always compared with the frozen model.</p>
            <div className="mt-5 grid gap-5 sm:grid-cols-2">
              <Slider label="Detector sensitivity" value={config.sensitivity} min={0.5} max={2} step={0.25} display={`${num(config.sensitivity, 2)}×`} onChange={(sensitivity) => set({ sensitivity })} hint="Higher finds more, and raises more false alarms" />
              <label className="grid content-start gap-1.5 text-[13px] text-muted">Random seed
                <input type="number" min={0} max={999999} required value={config.seed} onChange={(e) => set({ seed: Math.min(999_999, Math.max(0, Math.trunc(Number(e.target.value)))) })} className="h-9 rounded-md border border-line-strong bg-surface px-2 text-sm text-ink" />
              </label>
            </div>
          </Panel>
          <div className="flex flex-wrap items-center gap-4">
            <Button type="submit" size="lg"><Play /> Start simulation</Button>
            {serverConfigured && <Segmented label="Where to run" value={location} onChange={setLocation} options={[['browser', 'In this browser'], ['server', 'On the server']]} />}
            {serverConfigured && location === 'server' && <span className="text-[13px] text-muted">{server.data ? `Server ready, ${server.data.simulation_slots - server.data.active_simulations} of ${server.data.simulation_slots} slots free` : server.error ? 'The server does not answer' : 'Waking the server, this can take a minute'}</span>}
          </div>
        </form>
        <div className="grid content-start gap-5">
          <InjectDrift />
          <Notice><p>The same settings and seed replay the same payments, and a rerun gives the same results. Between this browser and a server, scores can differ in the last decimals.</p></Notice>
        </div>
      </div>
    </>
  )
}
