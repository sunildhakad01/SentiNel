import { cn } from '@/lib/utils'

/** The mark: two halves of an S, out of line with each other, joined by the sensor between them. */
export const Mark = ({ className }: { className?: string }) => (
  <svg viewBox="0 0 28 28" className={cn('size-7', className)} aria-hidden fill="none" strokeWidth="3" strokeLinecap="round">
    <path d="M21.5 7H11.5a4.2 4.2 0 0 0-4.2 4.2" stroke="currentColor" />
    <path d="M6.5 21h10a4.2 4.2 0 0 0 4.2-4.2" stroke="var(--accent)" />
    <circle cx="14" cy="14" r="2.4" fill="var(--signal)" />
  </svg>
)
export const Wordmark = ({ className }: { className?: string }) => (
  <span className={cn('inline-flex items-center gap-2 font-display text-lg font-bold tracking-tight', className)}>
    <Mark /> <span>Senti<span className="text-accent">N</span>el</span>
  </span>
)
