/// <reference lib="webworker" />
// Runs the tested `sentinel` Python package in WebAssembly. Nothing leaves the visitor's device.
import type { Explanation, FeatureDrift, Scenario, SessionConfig, Snapshot, Truth } from '@/lib/types'

export type Request =
  | { type: 'start'; run: number; config: SessionConfig; speed: number; engineUrl: string; pyodideUrl: string }
  | { type: 'pause' } | { type: 'resume' } | { type: 'stop' }
  | { type: 'speed'; speed: number }
  | { type: 'inject'; id: number; scenario: Scenario; intensity: number }
  | { type: 'explain'; id: number; index: number }
export type Update = { snapshot: Snapshot; features: FeatureDrift[] | null; truth: Truth | null }
export type Reply =
  | { type: 'progress'; message: string }
  | { type: 'update'; run: number; update: Update; throughput: number | null }
  | { type: 'result'; id: number; value: Explanation | number }
  | { type: 'failure'; id: number; message: string }
  | { type: 'fatal'; message: string }

interface Py {
  runPython(code: string): unknown
  loadPackage(names: string[]): Promise<unknown>
  unpackArchive(data: ArrayBuffer, format: string, options?: { extractDir: string }): void
  globals: { get(name: string): (...args: unknown[]) => unknown }
}

const post = (r: Reply) => self.postMessage(r)
const progress = (message: string) => post({ type: 'progress', message })

let engine: Promise<Py> | undefined
let speed = 400
let running = false
let timer: ReturnType<typeof setTimeout> | undefined
let sentPoints = 0
let ticks = 0
let throughput: number | null = null
let generation = 0
let run = 0

async function fetchBinary(url: string, sha256?: string) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Could not download ${url.split('/').pop()} (HTTP ${response.status}).`)
  const data = await response.arrayBuffer()
  if (sha256 && globalThis.crypto?.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
    if ([...digest].map((b) => b.toString(16).padStart(2, '0')).join('') !== sha256) throw new Error('An engine file failed its integrity check.')
  }
  return data
}

async function boot(engineUrl: string, pyodideUrl: string): Promise<Py> {
  progress('Downloading the Python runtime (about 30 MB, once)')
  const module = (await import(/* @vite-ignore */ `${pyodideUrl}pyodide.mjs`)) as { loadPyodide(o: object): Promise<Py> }
  const manifestResponse = await fetch(`${engineUrl}manifest.json`)
  if (!manifestResponse.ok) throw new Error('The engine files are missing from this deployment.')
  const manifest = await manifestResponse.json()
  const [py, river, archive] = await Promise.all([
    module.loadPyodide({ indexURL: pyodideUrl }),
    fetchBinary(engineUrl + manifest.river_wheel, manifest.river_sha256),
    fetchBinary(`${engineUrl}sentinel.zip`, manifest.archive_sha256),
  ])
  progress('Loading NumPy, SciPy and XGBoost')
  await py.loadPackage(['numpy', 'scipy', 'xgboost', 'narwhals'])
  progress('Starting the SentiNel engine')
  py.unpackArchive(river, 'wheel')
  py.unpackArchive(archive, 'zip', { extractDir: '/home/pyodide/engine' })
  py.runPython(`
import json, pathlib, sys
sys.path.insert(0, "/home/pyodide/engine")
from sentinel.models.batch.xgb import BatchModel
from sentinel.simulation.session import SessionConfig, SimulationSession
_champion = BatchModel.from_bytes(pathlib.Path("/home/pyodide/engine/champion.json").read_bytes())
_session = None

def js_start(config):
    global _session
    _session = SimulationSession(SessionConfig(**json.loads(config)), _champion)

def js_step(n):
    _session.step(int(n))
    return _session.finished

def js_update(since, with_features):
    return json.dumps({
        "snapshot": _session.snapshot(int(since)),
        "features": _session.feature_report() if with_features else None,
        "truth": _session.reveal() if _session.finished else None,
    })

def js_inject(scenario, intensity):
    return _session.inject_drift(scenario, float(intensity))

def js_explain(index):
    return json.dumps(_session.explain(int(index)))
`)
  return py
}

function sendUpdate(py: Py) {
  const update = JSON.parse(py.globals.get('js_update')(sentPoints, ticks % 8 === 0 || !running) as string) as Update
  sentPoints = update.snapshot.series_total
  ticks += 1
  post({ type: 'update', run, update, throughput })
}

const STEP = 25
/** Scores for at most ~250 ms, then yields so that pause and stop stay responsive. */
function loop(py: Py, budget = 0) {
  if (!running) return
  const began = performance.now()
  let done = 0
  let finished = false
  budget = Math.min(budget + speed * 0.3, Math.max(speed, STEP))
  while (budget >= STEP && !finished && performance.now() - began < 250) {
    finished = py.globals.get('js_step')(STEP) as boolean
    budget -= STEP
    done += STEP
  }
  if (done) throughput = done / ((performance.now() - began) / 1000)
  if (finished) running = false
  sendUpdate(py)
  if (running) timer = setTimeout(() => loop(py, budget), Math.max(10, 300 - (performance.now() - began)))
}

const describe = (e: unknown) => {
  const text = e instanceof Error ? e.message : String(e)
  return text.trim().split('\n').pop() || 'Unknown error'
}

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  try {
    if (data.type === 'start') {
      const mine = ++generation
      clearTimeout(timer)
      running = false
      speed = data.speed
      engine ??= boot(data.engineUrl, data.pyodideUrl)
      const py = await engine.catch((e) => { engine = undefined; throw e })
      if (mine !== generation) return
      progress('Warming up on 4,000 labelled transactions')
      py.globals.get('js_start')(JSON.stringify(data.config))
      sentPoints = ticks = 0
      run = data.run
      running = true
      loop(py)
      return
    }
    if (data.type === 'stop') { generation += 1; running = false; clearTimeout(timer); return }
    if (data.type === 'speed') { speed = data.speed; return }
    if (!engine) return
    const py = await engine
    if (data.type === 'pause') { running = false; clearTimeout(timer) }
    if (data.type === 'resume' && !running) { running = true; loop(py) }
    if (data.type === 'inject' || data.type === 'explain') {
      try {
        const value = data.type === 'inject'
          ? (py.globals.get('js_inject')(data.scenario, data.intensity) as number)
          : (JSON.parse(py.globals.get('js_explain')(data.index) as string) as Explanation)
        post({ type: 'result', id: data.id, value })
      } catch (e) {
        post({ type: 'failure', id: data.id, message: describe(e).replace(/^\w+Error: /, '') })
      }
    }
  } catch (e) {
    running = false
    post({ type: 'fatal', message: describe(e) })
  }
}
