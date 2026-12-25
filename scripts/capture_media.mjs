// Records README media from the running site. Build and preview the frontend first, then:
//   node scripts/capture_media.mjs http://localhost:4173/ docs/media
import { createRequire } from 'node:module'
import { mkdirSync } from 'node:fs'
const { chromium } = createRequire(new URL('../frontend/package.json', import.meta.url))('@playwright/test')
const [base = 'http://localhost:4173/', out = 'docs/media', only = 'all'] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const browser = await chromium.launch()

async function run(page) {
  await page.goto(base + '#/app')
  await page.getByRole('button', { name: 'Start demo' }).first().click()
  await page.getByText('Detection quality over').waitFor({ timeout: 90_000 })
}

if (only !== 'video') {
  const page = await browser.newPage({ viewport: { width: 1360, height: 850 }, deviceScaleFactor: 2, colorScheme: 'dark' })
  await page.goto(base)
  await page.waitForTimeout(2500)
  await page.screenshot({ path: `${out}/landing.png` })
  await run(page)
  await page.getByText('Finished').first().waitFor({ timeout: 90_000 })
  for (const [name, file] of [['Command Centre', 'command-centre'], ['Drift Observatory', 'drift-observatory'], ['Retraining Centre', 'retraining-centre'], ['Experiment Analytics', 'experiment-analytics'], ['Simulation Lab', 'simulation-lab']]) {
    await page.getByRole('link', { name }).first().click()
    await page.getByRole('heading', { level: 1, name }).waitFor()
    await page.waitForTimeout(1200)
    await page.screenshot({ path: `${out}/${file}.png` })
  }
  await page.getByRole('link', { name: 'Live Transactions' }).first().click()
  await page.getByRole('button', { name: 'Blocked' }).click()
  await page.getByRole('button', { name: /Inspect/ }).first().click()
  await page.waitForTimeout(1500)
  await page.screenshot({ path: `${out}/explanation.png` })
}
if (only !== 'stills') {
  // PNG frames of the live run, twice as fast as real time. Join them with ffmpeg:
  //   ffmpeg -framerate 8 -i docs/media/frames/%04d.png ... demo.gif
  mkdirSync(`${out}/frames`, { recursive: true })
  const page = await browser.newPage({ viewport: { width: 1180, height: 760 }, colorScheme: 'dark' })
  let n = 0
  const film = async (seconds) => {
    const end = Date.now() + seconds * 1000
    while (Date.now() < end) {
      const next = Date.now() + 250
      await page.screenshot({ path: `${out}/frames/${String(n++).padStart(4, '0')}.png` })
      if (seconds > 10 && (await page.getByText('Finished').count())) break
      await page.waitForTimeout(Math.max(0, next - Date.now()))
    }
  }
  await run(page)
  await film(80)
  await film(4)
  for (const name of ['Drift Observatory', 'Retraining Centre']) {
    await page.getByRole('link', { name }).first().click()
    await film(4)
  }
  console.log(`${n} frames`)
}
await browser.close()
