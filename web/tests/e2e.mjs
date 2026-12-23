// Browser test of the built site (dist/): `npm run build && node tests/e2e.mjs`. Uses the installed Chrome (CHROME env
// variable to override). Checks the threaded engine on an isolated page and the single-threaded fallback on a plain one.
import { spawn } from 'node:child_process'
import { chromium } from 'playwright-core'

const CHROME = process.env.CHROME ?? '/usr/local/bin/chromium'
const SHOTS = process.env.SHOTS ?? '.'
let failures = 0
const check = (ok, what) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`)
  if (!ok) failures++
}

// servers run in their own process group, so stopping one also stops the processes it started (npx -> vite)
function serve(cmd, args, port) {
  const proc = spawn(cmd, args, { stdio: 'ignore', detached: true })
  return { stop: () => { try { process.kill(-proc.pid) } catch {} }, url: `http://127.0.0.1:${port}/` }
}

async function waitFor(url) {
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(url)).ok) return } catch {}
    await new Promise((r) => setTimeout(r, 100))
  }
  throw new Error(`server at ${url} did not start`)
}

async function playOneMove(page, label) {
  await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.', null, { timeout: 20000 })
  check((await page.getAttribute('html', 'data-theme')) === 'dark', `${label}: dark mode is the default`)
  // a custom opponent made in the opponent maker: frank, thinking one second a move (keeps the test short)
  const cards = await page.$$eval('.card .name', (n) => n.map((e) => e.textContent))
  check(['Pip', 'Rosie', 'Milo', 'Ada', 'Frank', 'Nova'].every((n) => cards.includes(n)), `${label}: the gallery shows the characters (${cards.join(', ')})`)
  const badges = await page.$$eval('.card .badge', (b) => b.map((e) => e.textContent))
  check(badges.slice(0, 6).join(',') === 'Beginner,Easy,Medium,Hard,Expert,Master', `${label}: each character has its difficulty (${badges.slice(0, 6).join(', ')})`)
  await page.click('[data-opponent=frank]')
  await page.click('[data-testid=make-opponent]')
  await page.fill('[data-testid=maker-name]', 'quick frank')
  await page.$eval('[data-testid=maker-think]', (el) => { el.value = '1'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  await page.click('[data-testid=maker-save]')
  const selected = await page.$eval('.card.selected .name', (el) => el.textContent)
  check(selected === 'quick frank', `${label}: the new opponent is saved and selected (${selected})`)
  const sizes = () => page.$$eval('button.cell', (cells) => cells.map((c) => { const r = c.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)] }))
  const before = await sizes()
  // measure how long the main thread is ever blocked while the bot thinks
  await page.evaluate(() => {
    window.__gaps = []
    let last = performance.now()
    const tick = () => { const now = performance.now(); window.__gaps.push(now - last); last = now; if (window.__measure) requestAnimationFrame(tick) }
    window.__measure = true
    requestAnimationFrame(tick)
  })
  await page.click('[data-cell="40"]')
  try {
    await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.', null, { timeout: 20000 })
  } catch (e) {
    console.log(`status: ${await page.textContent('[data-testid=status]')}; engine: ${await page.textContent('[data-testid=engine]')}`)
    throw e
  }
  const worstGap = await page.evaluate(() => { window.__measure = false; return Math.max(...window.__gaps) })
  const after = await sizes()
  const square = after.every(([w, h]) => Math.abs(w - h) <= 1) && JSON.stringify(before) === JSON.stringify(after)
  check(square, `${label}: every cell stays square and the same size after X and O are placed (${after[40]})`)
  const shares = await page.$$eval('[data-testid=engine] td.num', (tds) => tds.map((t) => t.textContent))
  check(shares.length > 0 && shares.every((t) => /^\d+%$/.test(t)), `${label}: the move list shows shares in percent (${shares.join(' ')})`)
  const xs = await page.$$eval('button.cell.x', (b) => b.map((e) => Number(e.dataset.cell)))
  const os = await page.$$eval('button.cell.o', (b) => b.map((e) => Number(e.dataset.cell)))
  check(xs.length === 1 && xs[0] === 40, `${label}: the human's move is on the board`)
  check(os.length === 1 && Math.floor(os[0] / 9) === 4 && os[0] !== 40, `${label}: the bot answered in sub board 4 (cell ${os[0]})`)
  check(worstGap < 250, `${label}: the page stayed responsive while the bot thought (longest frame gap ${Math.round(worstGap)} ms)`)
}

const browser = await chromium.launch({ executablePath: CHROME, args: ['--no-sandbox'] })
try {
  // 1. isolated: vite preview sends the same headers as Netlify (public/_headers)
  const isolated = serve('npx', ['vite', 'preview', '--port', '4173', '--strictPort', '--host', '127.0.0.1'], 4173)
  try {
    await waitFor(isolated.url)
    const page = await browser.newPage()
    page.on('pageerror', (e) => check(false, `page error: ${e.message}`))
    page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`  browser ${m.type()}: ${m.text()}`) })
    await page.goto(isolated.url)
    check(await page.evaluate(() => self.crossOriginIsolated), 'isolated: the page is cross-origin isolated')
    const workersBefore = page.workers().length
    await playOneMove(page, 'isolated')
    check(page.workers().length > workersBefore + 2, `isolated: the engine started a pool of Web Workers (${page.workers().length} workers)`)
    await page.reload()
    await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.')
    const kept = await page.$eval('.card.selected .name', (el) => el.textContent)
    check(kept === 'quick frank', `isolated: the custom opponent is still there after a reload (${kept})`)
    await page.screenshot({ path: `${SHOTS}/e2e-isolated.png` })
  } finally {
    isolated.stop()
  }

  // 2. not isolated: a plain static server without the headers
  const plain = serve('python3', ['-m', 'http.server', '4174', '--bind', '127.0.0.1', '--directory', 'dist'], 4174)
  try {
    await waitFor(plain.url)
    const page = await browser.newPage()
    page.on('pageerror', (e) => check(false, `page error: ${e.message}`))
    await page.goto(plain.url)
    check(!(await page.evaluate(() => self.crossOriginIsolated)), 'plain: the page is not isolated')
    await playOneMove(page, 'plain')
    check(page.workers().length === 1, `plain: the single-threaded fallback ran in one worker (${page.workers().length})`)
    await page.screenshot({ path: `${SHOTS}/e2e-plain.png` })
  } finally {
    plain.stop()
  }
} finally {
  await browser.close()
}
console.log(failures ? `${failures} check(s) failed` : 'all checks passed')
process.exit(failures ? 1 : 0)
