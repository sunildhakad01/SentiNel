import { ArrowDown, ArrowUp, Search } from 'lucide-react'
import { useMemo, useState } from 'react'
import { TransactionSheet } from '@/components/Explanation'
import { PageTitle, RequireRun } from '@/components/Run'
import { DecisionBadge, Empty, FeedbackBadge, Panel, Segmented, Select, Table } from '@/components/ui'
import type { Decision, Transaction } from '@/lib/types'
import { clock, money, num, words } from '@/lib/utils'

type SortKey = 'timestamp' | 'amount' | 'risk_score'
export interface Filters { decision: Decision | 'all'; feedback: Transaction['feedback'] | 'all'; query: string; sort: SortKey; descending: boolean }

export function filterTransactions(rows: Transaction[], f: Filters) {
  const q = f.query.trim().toLowerCase()
  return rows
    .filter((t) => (f.decision === 'all' || t.decision === f.decision) && (f.feedback === 'all' || t.feedback === f.feedback))
    .filter((t) => !q || [t.transaction_id, t.customer_id, t.merchant_id, t.merchant_category].some((v) => v.toLowerCase().includes(q)))
    .sort((a, b) => (f.descending ? -1 : 1) * (a[f.sort] - b[f.sort] || a.index - b.index))
}

function Rows({ transactions }: { transactions: Transaction[] }) {
  const [filters, setFilters] = useState<Filters>({ decision: 'all', feedback: 'all', query: '', sort: 'timestamp', descending: true })
  const [open, setOpen] = useState<Transaction | null>(null)
  const rows = useMemo(() => filterTransactions(transactions, filters), [transactions, filters])
  const patch = (p: Partial<Filters>) => setFilters((f) => ({ ...f, ...p }))
  const header = (key: SortKey, label: string) => (
    <button type="button" className="inline-flex items-center gap-1 hover:text-ink" onClick={() => patch(filters.sort === key ? { descending: !filters.descending } : { sort: key, descending: true })}
      aria-label={`Sort by ${label.toLowerCase()}${filters.sort === key ? (filters.descending ? ', now descending' : ', now ascending') : ''}`}>
      {label}{filters.sort === key && (filters.descending ? <ArrowDown className="size-3" aria-hidden /> : <ArrowUp className="size-3" aria-hidden />)}
    </button>
  )
  return (
    <Panel>
      <div className="mb-5 flex flex-wrap items-end gap-4">
        <label className="grid min-w-52 flex-1 gap-1.5 text-[13px] text-muted">
          Search
          <span className="relative"><Search className="absolute top-2.5 left-2.5 size-4" aria-hidden />
            <input type="search" value={filters.query} onChange={(e) => patch({ query: e.target.value })} placeholder="Customer, merchant or category" className="h-9 w-full rounded-md border border-line-strong bg-surface pr-2 pl-8 text-sm text-ink placeholder:text-muted" />
          </span>
        </label>
        <Segmented label="Decision" value={filters.decision} onChange={(decision) => patch({ decision })} options={[['all', 'All'], ['approve', 'Approved'], ['review', 'Review'], ['block', 'Blocked']]} />
        <Select label="Verified label" className="w-40" value={filters.feedback} onChange={(e) => patch({ feedback: e.target.value as Filters['feedback'] })}>
          <option value="all">Any</option><option value="pending">Pending</option><option value="fraud">Fraud</option><option value="legitimate">Legitimate</option>
        </Select>
      </div>
      <p className="mb-3 text-[13px] text-muted" aria-live="polite">{num(rows.length)} of the {num(transactions.length)} most recent payments</p>
      {rows.length ? (
        <Table caption="Recent transactions" head={[header('timestamp', 'Time (UTC)'), 'Customer', 'Merchant', header('amount', 'Amount'), header('risk_score', 'Risk score'), 'Decision', 'Label', <span key="x" className="sr-only">Inspect</span>]}>
          {rows.map((t) => (
            <tr key={t.index} className="hover:bg-raised">
              <td className="whitespace-nowrap text-muted">{clock(t.timestamp)}</td>
              <td>{t.customer_id}</td>
              <td className="whitespace-nowrap">{t.merchant_id} <span className="text-muted">{words(t.merchant_category)}</span></td>
              <td>{money(t.amount, 2)}</td>
              <td><span className="flex items-center gap-2"><span className="h-1.5 w-14 rounded-sm bg-raised"><span className="block h-full rounded-sm" style={{ width: `${t.risk_score}%`, background: t.decision === 'block' ? 'var(--critical)' : t.decision === 'review' ? 'var(--warning)' : 'var(--line-strong)' }} /></span>{num(t.risk_score)}</span></td>
              <td><DecisionBadge decision={t.decision} /></td>
              <td><FeedbackBadge feedback={t.feedback} /></td>
              <td><button type="button" className="text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current" onClick={() => setOpen(t)} aria-label={`Inspect ${t.transaction_id}`}>Inspect</button></td>
            </tr>
          ))}
        </Table>
      ) : <Empty>No recent payment matches these filters.</Empty>}
      <TransactionSheet transaction={open} onClose={() => setOpen(null)} />
    </Panel>
  )
}

export default function Transactions() {
  return (
    <>
      <PageTitle title="Live Transactions">Every payment gets a score, a decision and, later, a verified label. Pause the run to inspect one in peace.</PageTitle>
      <RequireRun>{(s) => <Rows transactions={s.transactions} />}</RequireRun>
    </>
  )
}
