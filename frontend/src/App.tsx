import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Component, type ReactNode, lazy, useEffect } from 'react'
import { HashRouter, Link, Route, Routes, useLocation } from 'react-router-dom'
import { Button } from './components/ui'
import Layout from './pages/dashboard/Layout'
import Landing from './pages/landing/Landing'

const page = {
  Command: lazy(() => import('./pages/dashboard/CommandCentre')), Transactions: lazy(() => import('./pages/dashboard/Transactions')),
  Intelligence: lazy(() => import('./pages/dashboard/Intelligence')), Drift: lazy(() => import('./pages/dashboard/Drift')),
  Models: lazy(() => import('./pages/dashboard/Models')), Retraining: lazy(() => import('./pages/dashboard/Retraining')),
  Simulation: lazy(() => import('./pages/dashboard/Simulation')), Experiments: lazy(() => import('./pages/dashboard/Experiments')),
  Health: lazy(() => import('./pages/dashboard/Health')),
}
const client = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 2 } } })

class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError = (error: Error) => ({ error })
  render() {
    if (!this.state.error) return this.props.children
    return (
      <main className="mx-auto grid min-h-screen max-w-lg place-content-center gap-4 p-6">
        <h1 className="text-2xl font-bold">This page stopped working</h1>
        <p className="text-muted">{this.state.error.message}</p>
        <div><Button onClick={() => location.reload()}>Reload</Button></div>
      </main>
    )
  }
}
function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  return null
}

export default function App() {
  return (
    <Boundary>
      <QueryClientProvider client={client}>
        <HashRouter>
          <ScrollToTop />
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/app" element={<Layout />}>
              <Route index element={<page.Command />} />
              <Route path="transactions" element={<page.Transactions />} />
              <Route path="intelligence" element={<page.Intelligence />} />
              <Route path="drift" element={<page.Drift />} />
              <Route path="models" element={<page.Models />} />
              <Route path="retraining" element={<page.Retraining />} />
              <Route path="simulation" element={<page.Simulation />} />
              <Route path="experiments" element={<page.Experiments />} />
              <Route path="health" element={<page.Health />} />
            </Route>
            <Route path="*" element={<main className="grid min-h-screen place-content-center gap-3 p-6 text-center"><h1 className="text-2xl font-bold">There is nothing at this address</h1><Link className="text-accent underline" to="/">Go to the start page</Link></main>} />
          </Routes>
        </HashRouter>
      </QueryClientProvider>
    </Boundary>
  )
}
