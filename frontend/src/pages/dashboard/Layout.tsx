import { Activity, BookOpen, Boxes, FlaskConical, Gauge, HeartPulse, LineChart, ListOrdered, Moon, Radar, RefreshCw, ShieldAlert, Sun } from 'lucide-react'
import { Suspense, useEffect, useRef } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { Wordmark } from '@/components/Brand'
import { RunBar } from '@/components/Run'
import { Button, Skeleton } from '@/components/ui'
import { REPO } from '@/lib/data'
import { toggleTheme, useDark } from '@/lib/theme'
import { cn } from '@/lib/utils'

const NAV = [
  ['', 'Command Centre', Gauge], ['transactions', 'Live Transactions', ListOrdered], ['intelligence', 'Fraud Intelligence', ShieldAlert],
  ['drift', 'Drift Observatory', Radar], ['models', 'Model Registry', Boxes], ['retraining', 'Retraining Centre', RefreshCw],
  ['simulation', 'Simulation Lab', FlaskConical], ['experiments', 'Experiment Analytics', LineChart], ['health', 'System Health', HeartPulse],
] as const

export function ThemeToggle() {
  const dark = useDark()
  return <Button variant="ghost" size="icon" onClick={toggleTheme} aria-label={dark ? 'Use light theme' : 'Use dark theme'}>{dark ? <Sun /> : <Moon />}</Button>
}

export default function Layout() {
  const tabs = useRef<HTMLElement>(null)
  const { pathname } = useLocation()
  useEffect(() => {
    const active = tabs.current?.querySelector<HTMLElement>('[aria-current]')
    if (active && tabs.current) tabs.current.scrollLeft = active.offsetLeft - 48
  }, [pathname])
  return (
    <div className="lg:grid lg:min-h-screen lg:grid-cols-[232px_minmax(0,1fr)]">
      <a href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus() }} className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-accent focus:px-3 focus:py-2 focus:text-accent-ink">Skip to content</a>
      <aside className="sticky top-0 z-30 border-b bg-surface lg:h-screen lg:overflow-y-auto lg:border-r lg:border-b-0">
        <div className="flex h-14 items-center justify-between px-4">
          <Link to="/" aria-label="SentiNel home"><Wordmark /></Link>
          <ThemeToggle />
        </div>
        <nav aria-label="Dashboard" className="hidden gap-0.5 px-2 pb-4 lg:grid">
          {NAV.map(([to, label, Icon]) => (
            <NavLink key={to} to={to ? `/app/${to}` : '/app'} end={to === ''} className={({ isActive }) => cn('flex items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors', isActive ? 'bg-accent-soft font-medium text-accent' : 'text-muted hover:bg-raised hover:text-ink')}>
              <Icon className="size-4 shrink-0" aria-hidden />{label}
            </NavLink>
          ))}
        </nav>
        <p className="hidden border-t px-4 py-4 text-xs text-muted lg:block">
          Research prototype on simulated payments. Not a certified banking system.
          <a href={`${REPO}/tree/main/docs`} className="mt-2 flex items-center gap-1.5 text-ink underline decoration-current/40 underline-offset-4 hover:decoration-current"><BookOpen className="size-3.5" aria-hidden />Documentation</a>
        </p>
      </aside>
      <div className="min-w-0">
        <nav ref={tabs} aria-label="Dashboard sections" className="flex gap-1 relative overflow-x-auto border-b px-3 py-2 lg:hidden">
          {NAV.map(([to, label, Icon]) => (
            <NavLink key={to} to={to ? `/app/${to}` : '/app'} end={to === ''} className={({ isActive }) => cn('flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[13px]', isActive ? 'bg-accent-soft font-medium text-accent' : 'text-muted')}>
              <Icon className="size-3.5" aria-hidden />{label}
            </NavLink>
          ))}
        </nav>
        <RunBar />
        <main id="main" tabIndex={-1} className="mx-auto max-w-[1360px] px-4 py-6 outline-none sm:px-6">
          <Suspense fallback={<div role="status" className="grid gap-4"><Activity className="sr-only" /><Skeleton className="h-8 w-56" /><Skeleton className="h-64" /></div>}><Outlet /></Suspense>
        </main>
      </div>
    </div>
  )
}
