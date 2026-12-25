import type { Challenge, DriftEvent, Snapshot } from '@/lib/types'
import { eventLabel, featureLabel, money, num, words } from '@/lib/utils'
import { eventPosition } from './Run'
import { Badge, Empty, SeverityBadge, Table } from './ui'

const DETECTORS: Record<string, string> = { adwin: 'ADWIN', page_hinkley: 'Page–Hinkley', kswin: 'KSWIN', rolling_pr_auc: 'Rolling PR-AUC' }
export const detectorLabel = (d: string) => DETECTORS[d] ?? words(d)
export const signalLabel = (s: string) => (s.startsWith('feature:') ? featureLabel(s.slice(8)) : s === 'pr_auc' ? 'PR-AUC' : words(s).replace(/^./, (c) => c.toLowerCase()))

export function EventList({ snapshot, limit, onSelect, selected }: { snapshot: Snapshot; limit?: number; onSelect?(e: DriftEvent): void; selected?: number }) {
  const events = [...snapshot.events].reverse().slice(0, limit)
  if (!events.length) return <Empty>No drift confirmed so far. Raw alarms that fail the confirmation test are not listed.</Empty>
  return (
    <ol className="divide-y">
      {events.map((e) => {
        const body = (
          <>
            <span className="flex flex-wrap items-center justify-between gap-2"><span className="font-medium">{eventLabel(e.kind)}</span><SeverityBadge severity={e.severity} /></span>
            <span className="mt-0.5 block text-[13px] text-muted">After {num(eventPosition(e, snapshot))} transactions · {detectorLabel(e.detector)}{e.signal === 'pr_auc' ? '' : ` on ${signalLabel(e.signal)}`} · {num(e.reference_mean, 3)} → {num(e.current_mean, 3)}</span>
          </>
        )
        return (
          <li key={e.id} className={onSelect ? '' : 'py-2.5 first:pt-0 last:pb-0'}>
            {onSelect
              ? <button type="button" aria-pressed={selected === e.id} onClick={() => onSelect(e)} className="w-full rounded px-2 py-2.5 text-left text-sm hover:bg-raised aria-pressed:bg-raised">{body}</button>
              : <div className="text-sm">{body}</div>}
          </li>
        )
      })}
    </ol>
  )
}

export function ChallengeTable({ challenges, warmup }: { challenges: Challenge[]; warmup: number }) {
  if (!challenges.length) return <Empty>No challenger has been trained yet. A confirmed drift event or the regular schedule starts one.</Empty>
  return (
    <Table caption="Challenger evaluations" head={['After', 'Trigger', 'Challenger', 'PR-AUC (champion → challenger)', 'Cost (champion → challenger)', 'Outcome']}>
      {[...challenges].reverse().map((c) => (
        <tr key={`${c.challenger}-${c.sample}`} className="align-top">
          <td>{num(c.sample - warmup)}</td>
          <td>{words(c.trigger)}</td>
          <td>{c.challenger}<span className="block text-muted">{num(c.trained_on)} trained, {num(c.holdout)} held out</span></td>
          <td>{num(c.metrics.champion_pr_auc, 3)} → {num(c.metrics.challenger_pr_auc, 3)}</td>
          <td>{money(c.metrics.champion_cost)} → {money(c.metrics.challenger_cost)}</td>
          <td>{c.accepted ? <Badge tone="positive">promoted</Badge> : <><Badge>rejected</Badge><span className="mt-1 block max-w-64 text-muted">{c.reasons.join('; ')}</span></>}</td>
        </tr>
      ))}
    </Table>
  )
}
