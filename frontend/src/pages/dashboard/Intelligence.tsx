import { useState } from 'react'
import { BarChartView } from '@/components/Chart'
import { TransactionSheet } from '@/components/Explanation'
import { PageTitle, RequireRun } from '@/components/Run'
import { DecisionBadge, Empty, Panel, Table } from '@/components/ui'
import type { Snapshot, Transaction } from '@/lib/types'
import { money, num, pct, words } from '@/lib/utils'

/** Cases that still need an answer, most money at risk first. */
export const investigationQueue = (rows: Transaction[]) =>
  rows.filter((t) => t.decision !== 'approve' && t.feedback === 'pending').sort((a, b) => b.fraud_probability * b.amount - a.fraud_probability * a.amount)

const BINS = Array.from({ length: 20 }, (_, i) => `${i * 5}–${i * 5 + 5}`)

function Impact({ s }: { s: Snapshot }) {
  if (!s.static || !s.adaptive) return <Empty>Costs appear once the first labels arrive.</Empty>
  const parts = [['Fraud losses', 'fraud_loss', '--s3'], ['Wrongly declined payments', 'false_decline_cost', '--s4'], ['Review work', 'review_cost', '--s5']] as const
  const systems = [['Frozen model', s.static], ['Adaptive SentiNel', s.adaptive]] as const
  return (
    <>
      <BarChartView horizontal stacked label="Simulated cost by system and cost type" className="h-36" categories={systems.map(([n]) => n)} format={(v) => money(v)}
        series={parts.map(([name, key, color]) => ({ name, color, data: systems.map(([, p]) => p[key]) }))} />
      <Table className="mt-4" caption="Simulated financial impact" head={['System', 'Fraud losses', 'Wrong declines', 'Reviews', 'Total']}>
        {systems.map(([name, p]) => <tr key={name}><td>{name}</td>{parts.map(([, key]) => <td key={key}>{money(p[key])}</td>)}<td className="font-medium">{money(p.total_cost)}</td></tr>)}
        <tr><td>No fraud system at all</td><td colSpan={3} /><td className="font-medium">{money(s.no_system_cost)}</td></tr>
      </Table>
      <p className="mt-3 text-[13px] text-muted">Simulated estimates from a documented cost model on labelled payments of this run. No real money was protected.</p>
    </>
  )
}

export default function Intelligence() {
  const [open, setOpen] = useState<Transaction | null>(null)
  return (
    <>
      <PageTitle title="Fraud Intelligence">Where confirmed fraud comes from, how risk is distributed, and which cases an analyst should open first.</PageTitle>
      <RequireRun>
        {(s) => {
          const queue = investigationQueue(s.transactions).slice(0, 12)
          const categories = [...s.categories].sort((a, b) => b.recent + b.earlier - a.recent - a.earlier)
          return (
            <div className="grid gap-5 xl:grid-cols-2">
              <Panel title="Fraud by merchant category" note="Confirmed cases in the older and the newer half of the labelled payments. A shift between them shows a changing tactic.">
                <BarChartView horizontal label="Confirmed fraud by merchant category" className="h-80" format={(v) => num(v)} categories={categories.map((c) => words(c.category))}
                  series={[{ name: 'Older half', color: '--s4', data: categories.map((c) => c.earlier) }, { name: 'Newer half', color: '--s3', data: categories.map((c) => c.recent) }]} />
              </Panel>
              <Panel title="Risk score distribution" note={`Number of payments per score band. Payments above ${pct(s.policy.review_threshold)} fraud probability are reviewed, above ${pct(s.policy.block_threshold)} blocked.`}>
                <BarChartView label="Histogram of risk scores" className="h-80" categories={BINS} series={[{ name: 'Payments', color: '--s1', data: s.risk_histogram }]} format={(v) => num(v)} />
              </Panel>
              <Panel title="Investigation queue" note="Flagged and not yet verified, ordered by expected loss.">
                {queue.length ? (
                  <Table caption="Investigation queue" head={['Payment', 'Amount', 'Probability', 'Expected loss', 'Decision', <span key="x" className="sr-only">Inspect</span>]}>
                    {queue.map((t) => (
                      <tr key={t.index}><td>{t.customer_id} <span className="text-muted">→ {t.merchant_id}</span></td><td>{money(t.amount, 2)}</td><td>{pct(t.fraud_probability)}</td><td>{money(t.fraud_probability * t.amount, 2)}</td><td><DecisionBadge decision={t.decision} /></td>
                        <td><button type="button" className="text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current" onClick={() => setOpen(t)} aria-label={`Explain ${t.transaction_id}`}>Explain</button></td></tr>
                    ))}
                  </Table>
                ) : <Empty>No open cases among the most recent payments.</Empty>}
              </Panel>
              <Panel title="Financial impact"><Impact s={s} /></Panel>
            </div>
          )
        }}
      </RequireRun>
      <TransactionSheet transaction={open} onClose={() => setOpen(null)} />
    </>
  )
}
