import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { ReactElement } from 'react'
import benchmark from '../../../reports/benchmark/research.json'
import { type EngineState, engine } from '@/engine/store'
import type { Benchmark, Snapshot } from '@/lib/types'
import CommandCentre from '@/pages/dashboard/CommandCentre'
import Drift from '@/pages/dashboard/Drift'
import { investigationQueue } from '@/pages/dashboard/Intelligence'
import Retraining from '@/pages/dashboard/Retraining'
import Transactions, { filterTransactions } from '@/pages/dashboard/Transactions'
import { findings } from '@/pages/landing/Recorded'
import fixture from './fixture.json'

vi.mock('@/components/Chart', async (original) => ({
  ...(await original<object>()),
  LineChartView: ({ label }: { label: string }) => <div role="img" aria-label={label} />,
  BarChartView: ({ label }: { label: string }) => <div role="img" aria-label={label} />,
}))
const snapshot = fixture.snapshot as unknown as Snapshot
const base = engine.get()
const show = (ui: ReactElement, state: Partial<EngineState>) => {
  vi.spyOn(engine, 'get').mockReturnValue({ ...base, ...state })
  return render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter>{ui}</MemoryRouter></QueryClientProvider>)
}
const live: Partial<EngineState> = { phase: 'finished', snapshot, series: snapshot.series, features: fixture.features as never, truth: fixture.truth as never }

beforeEach(() => {
  // useSyncExternalStore holds a reference to the original getter, so state is set through it.
  vi.restoreAllMocks()
  vi.stubGlobal('fetch', async () => new Response(JSON.stringify(benchmark)))
})
vi.mock('@/engine/store', async (original) => {
  const m = await original<typeof import('@/engine/store')>()
  return { ...m, useEngine: () => m.engine.get() }
})

describe('states without data', () => {
  it('offers to start and shows no numbers', () => {
    show(<CommandCentre />, { phase: 'idle' })
    expect(screen.getByRole('button', { name: 'Start demo' })).toBeVisible()
    expect(screen.queryByText('Payments flagged')).toBeNull()
  })
  it('says that live inference is unavailable and shows no predictions', () => {
    show(<Transactions />, { phase: 'error', message: 'Could not download engine.' })
    expect(screen.getByRole('alert')).toHaveTextContent('Live inference is unavailable')
    expect(screen.queryByRole('table')).toBeNull()
  })
})

describe('live pages', () => {
  it('command centre reports the snapshot, not constants', () => {
    show(<CommandCentre />, live)
    expect(screen.getByText('Payments flagged').parentElement).toHaveTextContent(String(snapshot.alerts))
    expect(screen.getByText('PR-AUC, adaptive').parentElement).toHaveTextContent(snapshot.adaptive!.pr_auc!.toFixed(3))
  })
  it('drift observatory lets a visitor inspect an event', async () => {
    show(<Drift />, live)
    const first = snapshot.events[0]
    await userEvent.click(screen.getByRole('button', { name: new RegExp(`after ${(first.sample - snapshot.warmup).toLocaleString('en-US')} transactions, severity ${first.severity}`) }))
    expect(screen.getByText(String(first.magnitude.toFixed(2)))).toBeVisible()
    expect(screen.getByText('What really happened')).toBeVisible()
  })
  it('hides the truth until the run ends', () => {
    show(<Drift />, { ...live, phase: 'running', truth: null })
    expect(screen.getByText(/stays hidden until the run ends/)).toBeVisible()
    expect(screen.queryByText('actual drift')).toBeNull()
  })
  it('retraining shows the reasons for a rejection', () => {
    show(<Retraining />, live)
    const table = screen.getByRole('table', { name: 'Challenger evaluations' })
    expect(within(table).getAllByRole('row')).toHaveLength(snapshot.challenges.length + 1)
    const rejected = snapshot.challenges.find((c) => !c.accepted)!
    expect(within(table).getAllByText(rejected.reasons.join('; ')).length).toBeGreaterThan(0)
  })
  it('transactions can be filtered and searched', async () => {
    show(<Transactions />, live)
    const t = snapshot.transactions[0]
    await userEvent.type(screen.getByRole('searchbox'), t.customer_id)
    const rows = within(screen.getByRole('table')).getAllByRole('row').slice(1)
    expect(rows.length).toBe(snapshot.transactions.filter((x) => x.customer_id === t.customer_id).length)
    await userEvent.type(screen.getByRole('searchbox'), 'zzz')
    expect(screen.getByText('No recent payment matches these filters.')).toBeVisible()
  })
})

describe('selection logic', () => {
  it('sorts and filters', () => {
    const rows = filterTransactions(snapshot.transactions, { decision: 'approve', feedback: 'all', query: '', sort: 'amount', descending: false })
    expect(rows.every((r) => r.decision === 'approve')).toBe(true)
    expect(rows.map((r) => r.amount)).toEqual([...rows.map((r) => r.amount)].sort((a, b) => a - b))
  })
  it('puts the largest expected loss first and leaves out settled cases', () => {
    const base = { ...snapshot.transactions[0], decision: 'review' as const, feedback: 'pending' as const }
    const queue = investigationQueue([{ ...base, index: 1, amount: 10, fraud_probability: 0.9 }, { ...base, index: 2, amount: 500, fraud_probability: 0.3 }, { ...base, index: 3, feedback: 'fraud' }, { ...base, index: 4, decision: 'approve' }])
    expect(queue.map((t) => t.index)).toEqual([2, 1])
  })
})

describe('published findings', () => {
  // The landing page states these in words, so a new benchmark that contradicts them must fail here.
  const f = findings(benchmark as unknown as Benchmark)
  it('still supports the statements on the landing page', () => {
    for (const r of f.rows) expect(r.hybrid).toBeGreaterThan(r.frozen)
    expect(f.ablation.full - f.ablation.noOnline).toBeGreaterThan(0.05)
    expect(Math.abs(f.ablation.full - f.ablation.noDetection)).toBeLessThan((benchmark as unknown as Benchmark).ablation.sudden.full.pr_auc_post.std)
    expect(f.costLosses.length).toBeGreaterThan(0)
  })
})
