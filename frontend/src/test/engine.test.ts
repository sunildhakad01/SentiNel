import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiFailure, api, backoff } from '@/engine/api'
import { Engine } from '@/engine/store'
import { type Listener, ServerTransport, type Transport } from '@/engine/transports'
import type { Snapshot } from '@/lib/types'
import fixture from './fixture.json'

const snapshot = fixture.snapshot as unknown as Snapshot
const json = (body: unknown, status = 200, headers = {}) => new Response(JSON.stringify(body), { status, headers })

describe('engine store', () => {
  const calls: string[] = []
  let listener: Listener
  const fake = (_: string, l: Listener): Transport => {
    listener = l
    return { start: () => calls.push('start'), pause: () => calls.push('pause'), resume: () => calls.push('resume'), stop: () => calls.push('stop'), inject: async () => 1, explain: async () => { throw new Error('gone') } }
  }
  const partial = (from: number, to: number): Snapshot => ({ ...snapshot, status: 'ready', series: snapshot.series.slice(from, to), series_total: to })

  it('joins partial series without gaps or duplicates', () => {
    const e = new Engine(fake)
    e.start()
    listener.onUpdate({ snapshot: partial(0, 10) }, null)
    listener.onUpdate({ snapshot: partial(10, 12) }, null)
    listener.onUpdate({ snapshot: partial(10, 15) }, null) // a repeated poll after a lost response
    expect(e.get().series).toEqual(snapshot.series.slice(0, 15))
  })
  it('stays paused when a late update arrives, and ignores updates after stop', () => {
    const e = new Engine(fake)
    e.start()
    listener.onUpdate({ snapshot: partial(0, 3) }, null)
    e.pause()
    listener.onUpdate({ snapshot: partial(3, 4) }, null)
    expect(e.get().phase).toBe('paused')
    e.stop()
    listener.onUpdate({ snapshot: partial(4, 5) }, null)
    expect(e.get()).toMatchObject({ phase: 'idle', snapshot: null, series: [] })
  })
  it('clears old results when a new run starts', () => {
    const e = new Engine(fake)
    e.start()
    listener.onUpdate({ snapshot, truth: fixture.truth as never }, null)
    expect(e.get().phase).toBe('finished')
    e.start({ scenario: 'none' })
    expect(e.get()).toMatchObject({ phase: 'loading', snapshot: null, truth: null, series: [] })
  })
  it('keeps no predictions on screen after a fatal error before data', () => {
    const e = new Engine(fake)
    e.start()
    listener.onFatal('no WebAssembly')
    expect(e.get()).toMatchObject({ phase: 'error', message: 'no WebAssembly', snapshot: null })
  })
})

describe('API client', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('grows the retry delay exponentially up to a limit', () => {
    expect([0, 1, 2, 3, 10].map((n) => backoff(n))).toEqual([1000, 2000, 4000, 8000, 30_000])
  })
  it('turns structured errors and network failures into ApiFailure', async () => {
    vi.stubGlobal('fetch', async () => json({ error: { code: 'too_many_sessions', message: 'Full.' } }, 503, { 'Retry-After': '30' }))
    await expect(api('/x')).rejects.toMatchObject({ code: 'too_many_sessions', message: 'Full.', transient: true, retryAfter: 30 })
    vi.stubGlobal('fetch', async () => { throw new TypeError('network') })
    await expect(api('/x')).rejects.toMatchObject({ status: 0, transient: true })
    expect(new ApiFailure('bad', 422, 'validation_error').transient).toBe(false)
  })
})

describe('server transport', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })
  const listen = () => ({ onProgress: vi.fn(), onUpdate: vi.fn(), onReconnecting: vi.fn(), onFatal: vi.fn() })

  it('retries a cold start, then polls with the private token until the run ends', async () => {
    let starts = 0
    const seen: Headers[] = []
    vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
      if (url.includes('/start')) return ++starts < 3 ? json(null, 502) : json({ session_id: 'a', token: 'secret' }, 201)
      seen.push(new Headers(init.headers))
      if (url.includes('/features')) return json([])
      return json({ state: 'finished', error: null, snapshot, truth: fixture.truth })
    })
    const l = listen()
    new ServerTransport(l).start(snapshot.config, 400)
    await vi.runAllTimersAsync()
    expect(starts).toBe(3)
    expect(l.onReconnecting).toHaveBeenCalledTimes(2)
    expect(l.onUpdate).toHaveBeenCalledOnce()
    expect(seen.every((h) => h.get('X-Session-Token') === 'secret')).toBe(true)
    expect(l.onFatal).not.toHaveBeenCalled()
  })
  it('does not retry a rejected request', async () => {
    const fetch = vi.fn(async () => json({ error: { code: 'validation_error', message: 'Not valid.' } }, 422))
    vi.stubGlobal('fetch', fetch)
    const l = listen()
    new ServerTransport(l).start(snapshot.config, 400)
    await vi.runAllTimersAsync()
    expect(fetch).toHaveBeenCalledOnce()
    expect(l.onFatal).toHaveBeenCalledWith('Not valid.')
  })
  it('gives up after several attempts and says so', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('offline') })
    const l = listen()
    new ServerTransport(l).start(snapshot.config, 400)
    await vi.runAllTimersAsync()
    expect(l.onFatal).toHaveBeenCalledWith('The API did not answer.')
    expect(l.onUpdate).not.toHaveBeenCalled()
  })
})
