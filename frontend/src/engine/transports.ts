import type { Explanation, FeatureDrift, Scenario, SessionConfig, Snapshot, Truth } from '@/lib/types'
import { API_URL, ApiFailure, api, backoff, sleep } from './api'
import type { Reply, Request, Update } from './worker'

export interface Listener {
  onProgress(message: string): void
  onUpdate(update: Partial<Update>, throughput: number | null): void
  onReconnecting(message: string): void
  onFatal(message: string): void
}
/** Two ways to run the same Python session: in this browser, or on the FastAPI server. */
export interface Transport {
  start(config: SessionConfig, speed: number): void
  pause(): void
  resume(): void
  stop(): void
  setSpeed?(speed: number): void
  inject(scenario: Scenario, intensity: number): Promise<number>
  explain(index: number): Promise<Explanation>
}

const PYODIDE_URL = (import.meta.env.VITE_PYODIDE_URL as string | undefined) || 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/'

export class BrowserTransport implements Transport {
  private worker?: Worker
  private nextId = 1
  private run = 0
  private waiting = new Map<number, { resolve(v: never): void; reject(e: Error): void }>()

  constructor(private listener: Listener) {}

  private send(message: Request) {
    this.worker?.postMessage(message)
  }

  private open() {
    if (this.worker) return
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    this.worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.type === 'progress') this.listener.onProgress(data.message)
      else if (data.type === 'update') data.run === this.run && this.listener.onUpdate(data.update, data.throughput)
      else if (data.type === 'fatal') this.fail(data.message)
      else {
        const pending = this.waiting.get(data.id)
        this.waiting.delete(data.id)
        if (data.type === 'result') pending?.resolve(data.value as never)
        else pending?.reject(new Error(data.message))
      }
    }
    this.worker.onerror = (e) => this.fail(e.message || 'The in-browser engine could not start.')
  }

  private fail(message: string) {
    this.worker?.terminate()
    this.worker = undefined
    for (const p of this.waiting.values()) p.reject(new Error(message))
    this.waiting.clear()
    this.listener.onFatal(message)
  }

  private ask<T>(build: (id: number) => Request) {
    const id = this.nextId++
    return new Promise<T>((resolve, reject) => {
      if (!this.worker) return reject(new Error('The engine is not running.'))
      this.waiting.set(id, { resolve: resolve as (v: never) => void, reject })
      this.send(build(id))
    })
  }

  start(config: SessionConfig, speed: number) {
    this.open()
    this.send({ type: 'start', run: ++this.run, config, speed, engineUrl: new URL('engine/', document.baseURI).href, pyodideUrl: new URL(PYODIDE_URL, document.baseURI).href })
  }
  pause() { this.send({ type: 'pause' }) }
  resume() { this.send({ type: 'resume' }) }
  stop() { this.send({ type: 'stop' }) }
  setSpeed(speed: number) { this.send({ type: 'speed', speed }) }
  inject(scenario: Scenario, intensity: number) { return this.ask<number>((id) => ({ type: 'inject', id, scenario, intensity })) }
  explain(index: number) { return this.ask<Explanation>((id) => ({ type: 'explain', id, index })) }
}

interface Status { state: string; error: string | null; snapshot?: Snapshot; truth?: Truth }

export class ServerTransport implements Transport {
  private headers: Record<string, string> = {}
  private run = 0

  constructor(private listener: Listener) {}

  async start(config: SessionConfig, speed: number) {
    const mine = ++this.run
    this.listener.onProgress('Requesting a private session on the server')
    try {
      const session = await this.retry(mine, () =>
        api<{ session_id: string; token: string }>('/api/v1/simulation/start', { method: 'POST', body: JSON.stringify({ ...config, speed }), timeout: 90_000 }))
      if (!session) return
      this.headers = { 'X-Session-Id': session.session_id, 'X-Session-Token': session.token }
      await this.poll(mine)
    } catch (e) {
      if (mine === this.run) this.listener.onFatal((e as Error).message)
    }
  }

  /** Exponential backoff for transient failures; anything else is final. */
  private async retry<T>(mine: number, call: () => Promise<T>, attempts = 6): Promise<T | undefined> {
    for (let attempt = 0; mine === this.run; attempt++) {
      try {
        return await call()
      } catch (e) {
        const failure = e as ApiFailure
        if (!failure.transient || attempt + 1 >= attempts || (failure.retryAfter ?? 0) > 60) throw e
        const wait = failure.retryAfter ? failure.retryAfter * 1000 : backoff(attempt)
        this.listener.onReconnecting(`${failure.message} Retrying in ${Math.ceil(wait / 1000)} s.`)
        await sleep(wait)
      }
    }
    return undefined
  }

  private async poll(mine: number) {
    let since = 0
    for (let tick = 0; mine === this.run; tick++) {
      const s = await this.retry(mine, () => api<Status>(`/api/v1/simulation/status?since=${since}`, { headers: this.headers }))
      if (!s || mine !== this.run) return
      if (s.error) throw new Error(s.error)
      const done = ['finished', 'stopped', 'expired', 'failed'].includes(s.state)
      if (s.snapshot) {
        since = s.snapshot.series_total
        const features = tick % 6 === 0 || done
          ? await api<FeatureDrift[]>('/api/v1/simulation/features', { headers: this.headers }).catch(() => null)
          : null
        if (mine !== this.run) return
        this.listener.onUpdate({ snapshot: s.snapshot, features, truth: s.truth ?? null }, null)
      }
      if (done) return
      await sleep(1000)
    }
  }

  private command<T>(path: string, body?: object) {
    return api<T>(`/api/v1/simulation/${path}`, { method: 'POST', headers: this.headers, ...(body ? { body: JSON.stringify(body) } : {}) })
  }
  private quietly(call: Promise<unknown>) {
    call.catch((e: Error) => this.listener.onReconnecting(e.message))
  }
  pause() { this.quietly(this.command('pause')) }
  resume() { this.quietly(this.command('pause?resume=true')) }
  stop() {
    this.run += 1
    if (this.headers['X-Session-Id']) this.command('stop').catch(() => undefined) // expires by itself otherwise
    this.headers = {}
  }
  async inject(scenario: Scenario, intensity: number) {
    return (await this.command<{ injected_at: number }>('drift', { scenario, intensity })).injected_at
  }
  explain(index: number) { return api<Explanation>(`/api/v1/simulation/explain/${index}`, { headers: this.headers }) }
}

export const serverConfigured = API_URL !== ''
