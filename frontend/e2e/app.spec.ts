import AxeBuilder from '@axe-core/playwright'
import { type Page, expect, test } from '@playwright/test'

const PAGES = ['Command Centre', 'Live Transactions', 'Fraud Intelligence', 'Drift Observatory', 'Model Registry', 'Retraining Centre', 'Simulation Lab', 'Experiment Analytics', 'System Health']
const go = (page: Page, name: string) => page.getByRole('navigation', { name: 'Dashboard', exact: true }).getByRole('link', { name }).click()
const finished = (page: Page) => expect(page.getByTestId('phase')).toHaveText('Finished', { timeout: 90_000 })

function failOnErrors(page: Page) {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()))
  return () => expect(errors).toEqual([])
}

async function scan(page: Page, name: string) {
  const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()
  expect.soft(violations.map((v) => `${name}: ${v.id} ${v.nodes[0].html.slice(0, 160)}`)).toEqual([])
}

test('landing page presents the project and leads to the dashboard', async ({ page }) => {
  const check = failOnErrors(page)
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Fraud evolves.Intelligence adapts.')
  await expect(page.getByRole('link', { name: 'Explore GitHub Repository' }).first()).toHaveAttribute('href', 'https://github.com/sunildhakad01/SentiNel')
  await expect(page.getByRole('table')).toContainText('Recurring')
  const slider = page.getByRole('slider', { name: /Move through the run/ })
  await slider.fill('0.2')
  await expect(page.getByText(/At this point PR-AUC is/)).toBeVisible()
  await page.getByRole('link', { name: 'Launch Dashboard' }).first().click()
  await expect(page.getByRole('heading', { name: 'Command Centre' })).toBeVisible()
  check()
})

test('complete run in the browser: learn, detect, explain, inject', async ({ page }) => {
  const check = failOnErrors(page)
  await page.goto('/#/app/simulation')
  await page.getByRole('slider', { name: /Length/ }).fill('10000')
  await page.getByRole('slider', { name: /Replay speed/ }).fill('2000')
  await page.getByRole('button', { name: 'Start simulation' }).click()
  await expect(page.getByText('Payments flagged')).toBeVisible({ timeout: 90_000 })
  await expect(page.getByText('in this browser')).toBeVisible()
  await page.getByRole('button', { name: 'Pause' }).click()
  await expect(page.getByTestId('phase')).toHaveText('Paused')
  await go(page, 'Simulation Lab')
  await page.getByLabel('From now on').selectOption('incremental')
  await page.getByRole('button', { name: 'Inject now' }).click()
  await expect(page.getByText(/Incremental concept drift starts after/)).toBeVisible()
  await page.getByRole('button', { name: 'Resume' }).click()
  await finished(page)
  await go(page, 'Live Transactions')
  await page.getByRole('button', { name: /^Inspect sim-/ }).first().click()
  await expect(page.getByRole('heading', { name: 'Why the champion scores it this way' })).toBeVisible({ timeout: 20_000 })
  await scan(page, 'explanation')
  await page.keyboard.press('Escape')
  await go(page, 'Drift Observatory')
  await expect(page.getByText('What really happened')).toBeVisible()
  for (const name of PAGES) {
    await go(page, name)
    await page.getByRole('heading', { level: 1, name }).waitFor()
    await scan(page, `${name} with data`)
  }
  check()
})

test('complete run on the API server', async ({ page }) => {
  const check = failOnErrors(page)
  await page.goto('/#/app/health')
  await expect(page.getByText('sqlite')).toBeVisible()
  await go(page, 'Simulation Lab')
  await page.getByRole('button', { name: 'On the server' }).click()
  await expect(page.getByText(/Server ready/)).toBeVisible()
  await page.getByRole('slider', { name: /Length/ }).fill('5000')
  await page.getByRole('slider', { name: /Replay speed/ }).fill('2000')
  await page.getByRole('button', { name: 'Start simulation' }).click()
  await expect(page.getByText('on the server')).toBeVisible({ timeout: 30_000 })
  await finished(page)
  await go(page, 'Live Transactions')
  await page.getByRole('button', { name: /^Inspect sim-/ }).first().click()
  await expect(page.getByRole('heading', { name: 'Why the champion scores it this way' })).toBeVisible()
  check()
})

test('without an engine the site says so and still shows results', async ({ page }) => {
  await page.route('**/engine/manifest.json', (r) => r.abort())
  await page.goto('/#/app')
  await page.getByRole('main').getByRole('button', { name: 'Start demo' }).click()
  await expect(page.getByRole('alert')).toContainText('Live inference is unavailable', { timeout: 60_000 })
  await expect(page.getByText('Payments flagged')).toHaveCount(0)
  await go(page, 'Experiment Analytics')
  await expect(page.getByRole('heading', { name: 'Ablation: what each part contributes' })).toBeVisible()
})

for (const theme of ['dark', 'light']) {
  test(`every page is accessible and fits a phone (${theme})`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await page.addInitScript((t) => localStorage.setItem('sentinel-theme', t), theme)
    await page.goto('/')
    await page.getByRole('table').waitFor()
    await scan(page, 'landing')
    await page.goto('/#/app')
    for (const name of PAGES) {
      await go(page, name)
      await page.getByRole('heading', { level: 1, name }).waitFor()
      await page.waitForLoadState('networkidle')
      await scan(page, name)
    }
    await page.setViewportSize({ width: 375, height: 800 })
    for (const path of ['', 'app', 'app/simulation', 'app/experiments', 'app/drift', 'app/models']) {
      await page.goto(`/#/${path}`)
      await page.waitForLoadState('networkidle')
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), `/${path} overflows`).toBeLessThanOrEqual(0)
    }
  })
}
