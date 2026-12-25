import { useSyncExternalStore } from 'react'
import type { FeatureDrift, Scenario, SeriesPoint, SessionConfig, Snapshot, Truth } from '@/lib/types'
import { BrowserTransport, type Listener, ServerTransport, type Transport } from './transports'

export type Phase = 'idle' | 'loading' | 'running' | 'paused' | 'finished' | 'error'
export type Location = 'browser' | 'server'

export interface EngineState {
  phase: Phase
  location: Location
  message: string
  reconnecting: string | null
  speed: number
  /** Measured transactions per second while scoring (browser only). */
  throughput: number | null
  snapshot: Snapshot | null
  series: SeriesPoint[]
  features: FeatureDrift[]
  truth: Truth | null
}

export const DEFAULT_CONFIG: SessionConfig = {
  n_transactions: 15_000, scenario: 'sudden', onset: 0.4, intensity: 0.8, fraud_rate: 0.02, label_delay_hours: 6,
  correction_rate: 0.05, strategy: 'hybrid', sensitivity: 1, seed: 42,
}
const EMPTY = { snapshot: null, series: [], features: [], truth: null, throughput: null, reconnecting: null, message: '' }

export class Engine implements Listener {
  private state: EngineState = { ...EMPTY, phase: 'idle', location: 'browser', speed: 400 }
  private listeners = new Set<() => void>()
  private transports: Partial<Record<Location, Transport>> = {}

  constructor(private create: (location: Location, listener: Listener) => Transport = (location, listener) =>
    location === 'browser' ? new BrowserTransport(listener) : new ServerTransport(listener)) {}

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }
  get = () => this.state
  private set(patch: Partial<EngineState>) {
    this.state = { ...this.state, ...patch }
    for (const l of this.listeners) l()
  }
  private get transport() {
    return (this.transports[this.state.location] ??= this.create(this.state.location, this))
  }

  start(config: Partial<SessionConfig> = {}, speed = this.state.speed, location: Location = this.state.location) {
    if (this.state.phase !== 'idle') this.transport.stop()
    this.set({ ...EMPTY, phase: 'loading', location, speed, message: 'Preparing' })
    this.transport.start({ ...DEFAULT_CONFIG, ...config }, speed)
  }
  pause() { if (this.state.phase === 'running') { this.transport.pause(); this.set({ phase: 'paused' }) } }
  resume() { if (this.state.phase === 'paused') { this.transport.resume(); this.set({ phase: 'running' }) } }
  stop() { this.transport.stop(); this.set({ ...EMPTY, phase: 'idle' }) }
  setSpeed(speed: number) { this.set({ speed }); this.transport.setSpeed?.(speed) }
  inject(scenario: Scenario, intensity: number) { return this.transport.inject(scenario, intensity) }
  explain(index: number) { return this.transport.explain(index) }

  onProgress(message: string) { this.set({ phase: 'loading', message }) }
  onReconnecting(message: string) { this.set({ reconnecting: message }) }
  onFatal(message: string) { this.set({ phase: 'error', message, reconnecting: null }) }
  onUpdate({ snapshot, features, truth }: { snapshot?: Snapshot; features?: FeatureDrift[] | null; truth?: Truth | null }, throughput: number | null) {
    if (!snapshot || this.state.phase === 'idle') return
    const kept = snapshot.series_total - snapshot.series.length
    this.set({
      snapshot, throughput,
      series: [...this.state.series.slice(0, kept), ...snapshot.series],
      features: features?.length ? features : this.state.features,
      truth: truth ?? null, reconnecting: null,
      phase: snapshot.status === 'finished' ? 'finished' : this.state.phase === 'paused' ? 'paused' : 'running',
    })
  }
}

export const engine = new Engine()
export const useEngine = () => useSyncExternalStore(engine.subscribe, engine.get)
