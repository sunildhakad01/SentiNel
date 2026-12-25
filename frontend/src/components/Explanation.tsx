import { useQuery } from '@tanstack/react-query'
import { engine } from '@/engine/store'
import type { ModelExplanation, Transaction } from '@/lib/types'
import { clock, featureLabel, money, num, pct } from '@/lib/utils'
import { DecisionBadge, FeedbackBadge, Notice, Sheet, Skeleton } from './ui'

/** Diverging bars around zero: raises risk to the right, lowers it to the left. */
export function Contributions({ explanation }: { explanation: ModelExplanation }) {
  const max = Math.max(...explanation.contributions.map((c) => Math.abs(c.contribution)), 1e-9)
  return (
    <ul className="grid gap-2.5">
      {explanation.contributions.map((c) => {
        const up = c.contribution > 0
        const width = (Math.abs(c.contribution) / max) * 50
        return (
          <li key={c.feature} className="grid gap-1 text-[13px]">
            <span className="flex justify-between gap-3"><span>{featureLabel(c.feature)} <span className="text-muted">= {num(c.value, 2)}</span></span><span className="tabular-nums">{up ? '+' : '−'}{num(Math.abs(c.contribution), 2)}</span></span>
            <span className="relative h-2 rounded-sm bg-raised" title={c.description}>
              <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />
              <span className="absolute inset-y-0" style={{ width: `${width}%`, left: up ? '50%' : `${50 - width}%`, background: up ? 'var(--s3)' : 'var(--s4)', borderRadius: up ? '0 3px 3px 0' : '3px 0 0 3px' }} />
            </span>
          </li>
        )
      })}
    </ul>
  )
}

export function TransactionSheet({ transaction: t, onClose }: { transaction: Transaction | null; onClose(): void }) {
  const { data, error, isPending } = useQuery({ queryKey: ['explain', t?.transaction_id, t?.index], enabled: !!t, queryFn: () => engine.explain(t!.index), retry: false })
  return (
    <Sheet open={!!t} onClose={onClose} title={t ? `${money(t.amount, 2)} at ${t.merchant_id}` : ''} description={t ? `${t.transaction_id} · ${clock(t.timestamp)} UTC · simulated` : ''}>
      {t && (
        <div className="grid gap-6">
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 text-sm [&_dt]:text-[13px] [&_dt]:text-muted">
            <div><dt>Decision when scored</dt><dd className="mt-0.5"><DecisionBadge decision={t.decision} /></dd></div>
            <div><dt>Verified label</dt><dd className="mt-0.5"><FeedbackBadge feedback={t.feedback} /></dd></div>
            <div><dt>Adaptive fraud probability</dt><dd>{pct(t.fraud_probability, 2)} (risk score {num(t.risk_score)})</dd></div>
            <div><dt>Frozen model</dt><dd>{pct(t.static_probability, 2)}, {t.static_decision}</dd></div>
            <div><dt>Customer</dt><dd>{t.customer_id}</dd></div>
            <div><dt>Channel</dt><dd>{t.is_online ? 'Online' : 'In person'}, {t.merchant_category.replace('_', ' ')}</dd></div>
            <div className="col-span-2"><dt>Model version</dt><dd>{t.model_version}</dd></div>
          </dl>
          {error && <Notice>No explanation is available: {error.message}</Notice>}
          {isPending && !error && <Skeleton className="h-64" />}
          {data && (
            <>
              <section>
                <h3 className="font-semibold">Why the champion scores it this way</h3>
                <p className="mb-3 text-[13px] text-muted">TreeSHAP for {data.champion.model}, in {data.champion.units}. Orange raises risk, blue lowers it.</p>
                <Contributions explanation={data.champion} />
              </section>
              <section>
                <h3 className="font-semibold">What drives the blended score</h3>
                <p className="mb-3 text-[13px] text-muted">Occlusion: {data.served.units}.</p>
                <Contributions explanation={data.served} />
              </section>
              <p className="text-[13px] text-muted">{data.note}</p>
            </>
          )}
        </div>
      )}
    </Sheet>
  )
}
