import { CloudOff, Loader2, Pause, Play, RotateCcw, Square } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { type Phase, engine, useEngine } from '@/engine/store'
import { SCENARIOS } from '@/lib/data'
import type { DriftEvent, Snapshot } from '@/lib/types'
import { num } from '@/lib/utils'
import type { Marker } from './Chart'
import { Badge, Button, Notice, type Tone } from './ui'

const PHASE: Record<Phase, [string, Tone]> = {
  idle: ['Not started', 'neutral'], loading: ['Preparing', 'warning'], running: ['Live', 'accent'], paused: ['Paused', 'neutral'], finished: ['Finished', 'positive'], error: ['Stopped by an error', 'critical'],
}

/** Always visible in the dashboard: what is running, where, and how far it is. */
export function RunBar() {
  const s = useEngine()
  const [text, tone] = PHASE[s.phase]
  const progress = s.snapshot ? s.snapshot.processed / s.snapshot.total : 0
  return (
    <div className="sticky top-14 z-20 border-b bg-bg/95 lg:top-0">
      <div className="flex min-h-14 flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2 sm:px-6">
        <Badge tone={tone} data-testid="phase">{s.phase === 'running' && <span className="size-1.5 animate-pulse rounded-full bg-accent" aria-hidden />}{text}</Badge>
        {s.snapshot && (
          <p className="text-[13px] text-muted tabular-nums">
            <span className="text-ink">{num(s.snapshot.processed)}</span> of {num(s.snapshot.total)} transactions · {SCENARIOS[s.snapshot.config.scenario].label} · {s.location === 'browser' ? 'in this browser' : 'on the server'}
          </p>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          {s.snapshot && s.location === 'browser' && s.phase !== 'finished' && (
            <label className="mr-1 flex items-center gap-2 text-[13px] text-muted max-sm:hidden">
              Speed
              <select className="h-8 rounded-md border border-line-strong bg-surface px-1.5 text-ink" value={s.speed} onChange={(e) => engine.setSpeed(Number(e.target.value))}>
                {[100, 200, 400, 800, 2000].map((v) => <option key={v} value={v}>{num(v)}/s</option>)}
              </select>
            </label>
          )}
          {s.phase === 'running' && <Button size="sm" variant="outline" onClick={() => engine.pause()}><Pause /> Pause</Button>}
          {s.phase === 'paused' && <Button size="sm" onClick={() => engine.resume()}><Play /> Resume</Button>}
          {(s.phase === 'running' || s.phase === 'paused') && <Button size="sm" variant="ghost" onClick={() => engine.stop()} aria-label="Stop the simulation"><Square /></Button>}
          {s.phase === 'finished' && <Button size="sm" variant="outline" onClick={() => engine.start(s.snapshot?.config)}><RotateCcw /> Run again</Button>}
          {s.phase === 'idle' && <Button size="sm" onClick={() => engine.start()}><Play /> Start demo</Button>}
        </div>
      </div>
      {s.snapshot && <div className="h-0.5 bg-line"><div className="h-full bg-accent transition-[width] duration-300" style={{ width: `${progress * 100}%` }} /></div>}
      {s.reconnecting && <p role="status" className="flex items-center gap-2 border-t px-4 py-2 text-[13px] text-warning sm:px-6"><CloudOff className="size-4" aria-hidden />{s.reconnecting}</p>}
    </div>
  )
}

/** Renders its children only once there is live data; otherwise says plainly what is missing. */
export function RequireRun({ children }: { children(s: Snapshot): ReactNode }) {
  const s = useEngine()
  if (s.phase === 'loading') {
    return (
      <div role="status" className="grid min-h-72 place-content-center justify-items-center gap-3 rounded-lg border bg-surface p-8 text-center">
        <Loader2 className="size-6 animate-spin text-accent" aria-hidden />
        <p className="font-medium">{s.message}</p>
        <p className="max-w-md text-[13px] text-muted">
          {s.location === 'browser' ? 'The models run on your device. The first start takes up to half a minute; later starts use the browser cache.' : 'A sleeping free server needs about a minute to wake up.'}
        </p>
      </div>
    )
  }
  if (s.phase === 'error') {
    return (
      <Notice tone="critical">
        <p className="font-medium">Live inference is unavailable.</p>
        <p className="mt-1 text-muted">{s.message}</p>
        <p className="mt-1 text-muted">No predictions are shown in place of real ones. The recorded benchmark in Experiment Analytics does not need a live engine.</p>
        <div className="mt-3 flex flex-wrap gap-2">
          <Button size="sm" onClick={() => engine.start()}>Try again</Button>
          {s.location === 'server' && <Button size="sm" variant="outline" onClick={() => engine.start({}, s.speed, 'browser')}>Run in this browser instead</Button>}
        </div>
      </Notice>
    )
  }
  if (!s.snapshot) {
    return (
      <div className="grid gap-5 rounded-lg border bg-surface p-6 sm:p-8">
        <div className="max-w-2xl">
          <h2 className="text-xl font-semibold">Start a run to see live data</h2>
          <p className="mt-2 text-muted">
            SentiNel streams 15,000 simulated payments through a frozen fraud model and an adaptive one. Fraud tactics change along the way. Neither the models nor the drift detectors are told when.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={() => engine.start()}><Play /> Start demo</Button>
          <Link to="/app/simulation" className="text-sm text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current">Choose your own scenario</Link>
        </div>
        <p className="text-[13px] text-muted">Runs in your browser through WebAssembly. Downloads about 30 MB once; no data leaves your device.</p>
      </div>
    )
  }
  return <>{children(s.snapshot)}</>
}

export const eventPosition = (e: DriftEvent, s: Snapshot) => e.sample - s.warmup
export function runMarkers(s: Snapshot, onsets?: number[]): Marker[] {
  const events = s.events.map((e) => ({ x: eventPosition(e, s), label: 'Confirmed event', tone: 'muted' as const }))
  const promoted = s.challenges.filter((c) => c.accepted).map((c) => ({ x: c.sample - s.warmup, label: 'New champion', tone: 'signal' as const }))
  return [...events, ...promoted, ...(onsets ?? []).map((x) => ({ x, label: 'Actual drift', tone: 'critical' as const }))]
}
export const PageTitle = ({ title, children }: { title: string; children: ReactNode }) => (
  <header className="mb-6 max-w-3xl"><h1 className="text-2xl font-bold">{title}</h1><p className="mt-1.5 text-muted">{children}</p></header>
)
