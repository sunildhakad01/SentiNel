import { ArrowRight, Github } from '@/components/icons'
import { type ReactNode, Suspense, lazy } from 'react'
import { Link } from 'react-router-dom'
import { Wordmark } from '@/components/Brand'
import { Skeleton, buttonVariants } from '@/components/ui'
import { API_DOCS, REPO } from '@/lib/data'
import { cn } from '@/lib/utils'
import { ThemeToggle } from '@/pages/dashboard/Layout'
import { BoundaryField } from './BoundaryField'

// ECharts is large; the first screen does not need it.
const RecordedRun = lazy(() => import('./Recorded').then((m) => ({ default: m.RecordedRun })))
const Findings = lazy(() => import('./Recorded').then((m) => ({ default: m.Findings })))

const Section = ({ id, title, lead, children, className }: { id: string; title: string; lead?: ReactNode; children: ReactNode; className?: string }) => (
  <section id={id} aria-labelledby={`${id}-title`} className={cn('scroll-mt-16 border-t py-16 sm:py-24', className)}>
    <div className="mx-auto max-w-6xl px-5 sm:px-8">
      <h2 id={`${id}-title`} className="max-w-3xl text-3xl font-bold sm:text-4xl">{title}</h2>
      {lead && <p className="mt-4 max-w-2xl text-lg text-muted">{lead}</p>}
      <div className="mt-10"><Suspense fallback={<Skeleton className="h-72" />}>{children}</Suspense></div>
    </div>
  </section>
)

const FLOW: [string, string][] = [
  ['Payment', 'Validated and turned into 20 features from the past only'],
  ['Three models', 'A gradient-boosted champion, an adaptive forest and an online logistic regression'],
  ['One score', 'Blended by recent loss, calibrated, compared with cost-based thresholds'],
  ['Verified label', 'Arrives hours later; reviewed cases first'],
  ['Adaptation', 'Online models learn, detectors test for drift, challengers compete for the champion role'],
]
const CAPABILITIES: [string, string][] = [
  ['Learns from each verified label', 'No waiting for the next training run. Repeated or corrected labels never count twice.'],
  ['Separates kinds of drift', 'Changed inputs, changed prevalence and a changed meaning of fraud call for different responses.'],
  ['Replaces models only on evidence', 'A challenger must beat the champion on held-out payments, on quality and on cost.'],
  ['Explains its decisions', 'TreeSHAP shows what moved a score, for every transaction you open.'],
  ['Counts the cost of both errors', 'Missed fraud, blocked customers and analyst time all have a price in the thresholds.'],
  ['Runs without a server', 'The same Python code that is tested in CI runs in your browser through WebAssembly.'],
]
const STACK: [string, string][] = [
  ['Machine learning', 'XGBoost, River, NumPy, SciPy, SHAP, Optuna'], ['Drift detection', 'ADWIN, Page–Hinkley, KSWIN, PSI, Evidently'],
  ['Backend', 'FastAPI, SQLAlchemy, Alembic, PostgreSQL'], ['Frontend', 'React, TypeScript, Tailwind CSS, Apache ECharts, Pyodide'], ['Operations', 'GitHub Actions, MLflow, Docker, GitHub Pages'],
]

export default function Landing() {
  return (
    <>
      <header className="sticky top-0 z-30 border-b bg-bg/95">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-5 sm:px-8">
          <Wordmark />
          <nav aria-label="Main" className="flex items-center gap-1 text-sm sm:gap-2">
            <a href={`${REPO}/tree/main/docs`} className="rounded-md px-3 py-2 text-muted hover:text-ink max-sm:hidden">Docs</a>
            {API_DOCS && <a href={API_DOCS} className="rounded-md px-3 py-2 text-muted hover:text-ink max-sm:hidden">API</a>}
            <a href={REPO} className="rounded-md p-2 text-muted hover:text-ink" aria-label="GitHub repository"><Github className="size-5" /></a>
            <ThemeToggle />
          </nav>
        </div>
      </header>
      <main>
        <section className="mx-auto grid max-w-6xl items-center gap-10 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[minmax(0,11fr)_minmax(0,10fr)] lg:gap-14">
          <div>
            <h1 className="text-5xl leading-[1.04] font-extrabold tracking-[-0.035em] sm:text-[55px]">Fraud evolves.<br /><span className="text-accent">Intelligence adapts.</span></h1>
            <p className="mt-6 max-w-xl text-lg text-muted"><strong className="font-semibold text-ink">SentiNel</strong> is a self-adaptive financial fraud intelligence system that continuously learns, detects evolving fraud patterns and intelligently manages model degradation.</p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/app" className={buttonVariants({ size: 'lg' })}>Launch Dashboard <ArrowRight /></Link>
              <a href={REPO} className={buttonVariants({ variant: 'outline', size: 'lg' })}>Explore GitHub Repository</a>
            </div>
            <p className="mt-6 text-[13px] text-muted">A research and portfolio prototype on simulated payments, not a certified banking system.</p>
          </div>
          <figure>
            <div className="overflow-hidden rounded-xl border bg-surface"><BoundaryField className="block h-[340px] w-full sm:h-[420px]" /></div>
            <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-muted">
              <span className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-s3" />Fraud</span>
              <span className="flex items-center gap-1.5"><span className="w-5 border-t-2 border-dashed border-s2" />Frozen boundary</span>
              <span className="flex items-center gap-1.5"><span className="w-5 border-t-2 border-accent" />Adaptive boundary</span>
              <span>Illustration of concept drift</span>
            </figcaption>
          </figure>
        </section>

        <Section id="problem" title="A fraud model is out of date the day fraudsters notice it" lead="Fraud is an adversary, not a fixed pattern. Once a tactic stops working, it is replaced.">
          <div className="grid gap-x-14 gap-y-8 text-[17px] md:grid-cols-2">
            <p>A conventional model learns yesterday's fraud and is then frozen. It keeps answering with the same confidence while the relationship it learned dissolves. This is <strong>concept drift</strong>: the same payment, with the same features, now means something else.</p>
            <p>The failure is quiet. Labels arrive hours or weeks later, genuine fraud is rare, and inputs can look normal while the meaning changes. Retraining on a calendar helps, but it reacts late and can just as easily replace a good model with a worse one.</p>
          </div>
        </Section>

        <Section id="drift" title="Watch a frozen model lose its grip" lead="Drag through a recorded run. Neither model knows that a change is coming."><RecordedRun /></Section>

        <Section id="architecture" title="A loop that keeps closing" lead="Every verified outcome flows back into the models, the detectors and the thresholds.">
          <ol className="grid gap-px overflow-hidden rounded-xl border bg-line md:grid-cols-5">
            {FLOW.map(([t, d], i) => (
              <li key={t} className="relative bg-surface p-5">
                <h3 className="font-semibold">{t}</h3><p className="mt-1.5 text-sm text-muted">{d}</p>
                {i < FLOW.length - 1 && <ArrowRight className="absolute top-6 -right-2 z-10 hidden size-4 bg-surface text-accent md:block" aria-hidden />}
              </li>
            ))}
          </ol>
          <p className="mt-4 text-sm text-muted">The last step feeds the second one: the next payment meets a slightly different system. <a className="text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current" href={`${REPO}/blob/main/docs/architecture.md`}>Read the architecture</a></p>
        </Section>

        <Section id="capabilities" title="What it does">
          <dl className="grid gap-x-12 gap-y-9 sm:grid-cols-2 lg:grid-cols-3">{CAPABILITIES.map(([t, d]) => <div key={t}><dt className="font-display text-lg font-semibold">{t}</dt><dd className="mt-1.5 text-muted">{d}</dd></div>)}</dl>
        </Section>

        <Section id="findings" title="What the experiments show" lead="Eight systems, seven kinds of change, five held-out seeds. Including the parts that did not work."><Findings />
          <p className="mt-8 text-sm"><Link className="text-accent underline decoration-current/40 underline-offset-4 hover:decoration-current" to="/app/experiments">See all results, curves and ablations</Link></p>
        </Section>

        <Section id="method" title="Method and limits">
          <div className="grid gap-12 md:grid-cols-2">
            <div><h3 className="text-lg font-semibold">How it was tested</h3>
              <ul className="mt-3 grid list-disc gap-2 pl-5 text-muted marker:text-accent">
                <li>Every payment is scored first and learned from later, never the other way around.</li>
                <li>Features use only what was known at that moment. Labels arrive with a delay.</li>
                <li>The moment of drift stays hidden from models and detectors.</li>
                <li>Tuning used different random seeds from the ones reported here.</li>
              </ul>
            </div>
            <div><h3 className="text-lg font-semibold">What it cannot tell you</h3>
              <ul className="mt-3 grid list-disc gap-2 pl-5 text-muted marker:text-s3">
                <li>The payments are simulated. Real fraudsters are more inventive than a generator.</li>
                <li>Savings are estimates from an assumed cost model. No real loss was prevented.</li>
                <li>Blocked payments still receive a label here. In practice many never do.</li>
                <li>It is not certified, audited or suited to processing real transactions.</li>
              </ul>
            </div>
          </div>
        </Section>

        <Section id="stack" title="Built with">
          <dl className="divide-y border-y">{STACK.map(([t, d]) => <div key={t} className="grid gap-1 py-3.5 sm:grid-cols-[14rem_1fr]"><dt className="font-medium">{t}</dt><dd className="text-muted">{d}</dd></div>)}</dl>
          <div className="mt-12 flex flex-wrap items-center gap-3">
            <Link to="/app" className={buttonVariants({ size: 'lg' })}>Launch Dashboard <ArrowRight /></Link>
            <a href={REPO} className={buttonVariants({ variant: 'outline', size: 'lg' })}>Explore GitHub Repository</a>
          </div>
        </Section>
      </main>
      <footer className="border-t py-8 text-[13px] text-muted">
        <div className="mx-auto flex max-w-6xl flex-wrap justify-between gap-3 px-5 sm:px-8"><p>SentiNel, MIT licence. Simulated data only; never enter real payment details.</p><p><a className="hover:text-ink" href={`${REPO}/blob/main/docs/limitations.md`}>Limitations</a> · <a className="hover:text-ink" href={`${REPO}/blob/main/docs/security_and_privacy.md`}>Security and privacy</a></p></div>
      </footer>
    </>
  )
}
