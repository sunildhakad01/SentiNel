// Small component set following shadcn/ui conventions (variants with cva, Radix for dialogs).
import * as DialogPrimitive from '@radix-ui/react-dialog'
import { cva, type VariantProps } from 'class-variance-authority'
import { AlertTriangle, CheckCircle2, CircleAlert, Clock, Info, X } from 'lucide-react'
import type { ButtonHTMLAttributes, ComponentProps, HTMLAttributes, ReactNode, SelectHTMLAttributes } from 'react'
import type { Severity } from '@/lib/types'
import { cn } from '@/lib/utils'

export const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 rounded-md font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        primary: 'bg-accent text-accent-ink hover:bg-accent/85',
        outline: 'border border-line-strong bg-transparent text-ink hover:bg-raised',
        ghost: 'text-muted hover:bg-raised hover:text-ink',
      },
      size: { sm: 'h-8 px-3 text-[13px]', md: 'h-10 px-4 text-sm', lg: 'h-12 px-6 text-[15px]', icon: 'size-9' },
    },
    defaultVariants: { variant: 'primary', size: 'md' },
  },
)
export function Button({ className, variant, size, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & VariantProps<typeof buttonVariants>) {
  return <button type="button" className={cn(buttonVariants({ variant, size }), className)} {...props} />
}

export function Panel({ title, note, action, children, className, ...props }: Omit<HTMLAttributes<HTMLElement>, 'title'> & { title?: ReactNode; note?: ReactNode; action?: ReactNode }) {
  return (
    <section className={cn('min-w-0 rounded-lg border bg-surface p-4 sm:p-5', className)} {...props}>
      {title && (
        <header className="mb-4 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
          <div className="min-w-0">
            <h2 className="text-[15px] font-semibold">{title}</h2>
            {note && <p className="mt-0.5 text-[13px] text-muted">{note}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

const tones = {
  neutral: 'text-muted border-line-strong', accent: 'text-accent border-accent/50 bg-accent-soft',
  critical: 'text-critical border-critical/50', warning: 'text-warning border-warning/50', positive: 'text-positive border-positive/50',
}
export type Tone = keyof typeof tones
export function Badge({ tone = 'neutral', className, ...props }: HTMLAttributes<HTMLSpanElement> & { tone?: Tone }) {
  return <span className={cn('inline-flex items-center gap-1 rounded border px-1.5 py-px text-xs font-medium whitespace-nowrap [&_svg]:size-3', tones[tone], className)} {...props} />
}
const severityStyle: Record<Severity, [Tone, typeof Info]> = {
  low: ['neutral', Info], medium: ['warning', CircleAlert], high: ['critical', AlertTriangle], critical: ['critical', AlertTriangle],
}
export function SeverityBadge({ severity }: { severity: Severity }) {
  const [tone, Icon] = severityStyle[severity]
  return <Badge tone={tone}><Icon aria-hidden />{severity}</Badge>
}
const decisionTone = { approve: 'neutral', review: 'warning', block: 'critical' } as const
export const DecisionBadge = ({ decision }: { decision: keyof typeof decisionTone }) => <Badge tone={decisionTone[decision]}>{decision}</Badge>
export function FeedbackBadge({ feedback }: { feedback: 'pending' | 'legitimate' | 'fraud' }) {
  if (feedback === 'pending') return <Badge><Clock aria-hidden />pending</Badge>
  return feedback === 'fraud' ? <Badge tone="critical"><AlertTriangle aria-hidden />fraud</Badge> : <Badge tone="positive"><CheckCircle2 aria-hidden />legitimate</Badge>
}

export function Metric({ label, value, detail, className }: { label: ReactNode; value: ReactNode; detail?: ReactNode; className?: string }) {
  return (
    <div className={cn('min-w-0', className)}>
      <dt className="text-[13px] text-muted">{label}</dt>
      <dd className="mt-1 font-display text-2xl font-semibold tracking-tight">{value}</dd>
      {detail && <dd className="mt-0.5 text-[13px] text-muted">{detail}</dd>}
    </div>
  )
}
/** One ruled strip instead of a row of separate cards. */
export const MetricStrip = ({ children, className }: { children: ReactNode; className?: string }) => (
  <dl className={cn('grid grid-cols-2 gap-px overflow-hidden rounded-lg border bg-line lg:grid-cols-4 [&>div]:bg-surface [&>div]:p-4 sm:[&>div]:p-5', className)}>{children}</dl>
)

export function Select({ label, className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement> & { label: string }) {
  return (
    <label className={cn('grid content-start gap-1.5 text-[13px] text-muted', className)}>
      {label}
      <select className="h-9 w-full rounded-md border border-line-strong bg-surface px-2 text-sm text-ink" {...props}>{children}</select>
    </label>
  )
}
export function Slider({ label, value, display, onChange, hint, ...props }: Omit<ComponentProps<'input'>, 'onChange' | 'value'> & { label: string; value: number; display: string; hint?: string; onChange(v: number): void }) {
  return (
    <label className="grid content-start gap-1.5 text-[13px]">
      <span className="flex justify-between text-muted">{label}<span className="font-medium text-ink tabular-nums">{display}</span></span>
      <input type="range" aria-label={label} className="w-full accent-accent" value={value} aria-valuetext={display} onChange={(e) => onChange(Number(e.target.value))} {...props} />
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </label>
  )
}
export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: readonly (readonly [NoInfer<T>, string])[]; onChange(v: NoInfer<T>): void }) {
  return (
    <div role="group" aria-label={label} className="inline-flex max-w-full overflow-x-auto rounded-md border border-line-strong p-0.5">
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}
          className={cn('rounded px-2.5 py-1 text-[13px] whitespace-nowrap transition-colors', v === value ? 'bg-raised font-medium text-ink' : 'text-muted hover:text-ink')}>
          {text}
        </button>
      ))}
    </div>
  )
}

export function Table({ head, children, caption, className }: { head: ReactNode[]; children: ReactNode; caption: string; className?: string }) {
  return (
    <div className={cn('-mx-4 overflow-x-auto px-4 sm:-mx-5 sm:px-5', className)} tabIndex={0} role="region" aria-label={caption}>
      <table className="w-full text-left text-[13px] [&_td]:border-t [&_td]:py-2 [&_td]:pr-4 [&_th]:pr-4 [&_th]:pb-2 [&_th]:font-medium [&_th]:text-muted [&_:is(td,th):last-child]:pr-0">
        <caption className="sr-only">{caption}</caption>
        <thead><tr>{head.map((h, i) => <th key={i} scope="col" className="whitespace-nowrap">{h}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  )
}

export const Empty = ({ children }: { children: ReactNode }) => <p className="py-8 text-center text-sm text-muted">{children}</p>
export const Skeleton = ({ className }: { className?: string }) => <div className={cn('animate-pulse rounded bg-raised', className)} />
export function Notice({ tone = 'neutral', children }: { tone?: Tone; children: ReactNode }) {
  const Icon = tone === 'critical' ? AlertTriangle : Info
  return (
    <div role={tone === 'critical' ? 'alert' : 'status'} className={cn('flex gap-2.5 rounded-lg border bg-surface p-3.5 text-sm [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0', tones[tone], 'bg-surface')}>
      <Icon aria-hidden /><div className="min-w-0 text-ink">{children}</div>
    </div>
  )
}

export function Sheet({ open, onClose, title, description, children }: { open: boolean; onClose(): void; title: string; description: string; children: ReactNode }) {
  return (
    <DialogPrimitive.Root open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-black/55" />
        <DialogPrimitive.Content className="fixed inset-y-0 right-0 z-50 w-full max-w-lg overflow-y-auto border-l bg-surface p-5 shadow-2xl sm:p-6">
          <div className="mb-5 flex items-start justify-between gap-4">
            <div>
              <DialogPrimitive.Title className="text-lg font-semibold">{title}</DialogPrimitive.Title>
              <DialogPrimitive.Description className="text-[13px] text-muted">{description}</DialogPrimitive.Description>
            </div>
            <DialogPrimitive.Close asChild><Button variant="ghost" size="icon" aria-label="Close"><X /></Button></DialogPrimitive.Close>
          </div>
          {children}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}
