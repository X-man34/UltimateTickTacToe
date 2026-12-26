// Browser test of the built site (dist/): `npm run build && node tests/e2e.mjs`. Uses the CHROME env variable, else a
// Chromium at /usr/local/bin/chromium, else Playwright's own (`npx playwright-core install chromium`). Checks the threaded
// engine on an isolated page and the single-threaded fallback on a plain one.
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { startRelay } from './relay.mjs'

const CHROME = process.env.CHROME ?? (existsSync('/usr/local/bin/chromium') ? '/usr/local/bin/chromium' : chromium.executablePath())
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
  // Play Frank in the threaded build and Eugene in the single-threaded build.
  const model = label === 'isolated' ? 'frank' : 'eugene'
  const opponentName = `quick ${model}`
  const cards = await page.$$eval('.card .name', (n) => n.map((e) => e.textContent))
  check(['Pip', 'Rosie', 'Milo', 'Ada', 'Frank', 'Nova'].every((n) => cards.includes(n)), `${label}: the gallery shows the characters (${cards.join(', ')})`)
  const badges = await page.$$eval('.card .badge', (b) => b.map((e) => e.textContent))
  check(badges.slice(0, 8).join(',') === '2 players,Online,Beginner,Easy,Medium,Hard,Expert,Master', `${label}: a friend here, one online, then each character with its difficulty (${badges.slice(0, 8).join(', ')})`)
  await page.hover('[data-opponent=ada]')
  await page.waitForTimeout(300)
  const tip = await page.$eval('[data-testid=tip-ada]', (el) => [getComputedStyle(el).opacity, el.textContent])
  check(tip[0] === '1' && tip[1].includes('owl'), `${label}: hovering a character shows its description (${tip[1].trim().slice(0, 40)}...)`)
  await page.click('[data-opponent=frank]')
  await page.click('[data-testid=make-opponent]')
  await page.fill('[data-testid=maker-name]', opponentName)
  const methods = await page.$$eval('[data-testid=maker] .method-name', (m) => m.map((e) => e.textContent))
  check(methods.join(',') === 'Default,Bob AI,Frank AI,Eugene AI', `${label}: the available search methods are ${methods.join(', ')}`)
  const modelInput = page.getByTestId(`maker-base-${model}`)
  await page.locator('label.method').filter({ has: modelInput }).click()
  check(await modelInput.isChecked(), `${label}: the maker can select ${model}`)
  await page.$eval('[data-testid=maker-stupidity]', (el) => { el.value = '40'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  const stupidityLabel = await page.$eval('[data-testid=maker-stupidity]', (el) => el.closest('label').textContent.trim())
  check(/wins about 30% against full strength/.test(stupidityLabel), `${label}: the stupidity slider shows its calibrated strength (${stupidityLabel})`)
  await page.$eval('[data-testid=maker-stupidity]', (el) => { el.value = '0'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  const threadsLabel = await page.$eval('[data-testid=maker-threads]', (el) => el.closest('label').textContent)
  check(/Threads: Max/.test(threadsLabel), `${label}: threads all the way left say Max`)
  await page.click('[data-testid=maker-end-time]')
  await page.$eval('[data-testid=maker-think]', (el) => { el.value = '1'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  await page.click('[data-testid=maker-save]')
  const selected = await page.$eval('.card.selected .name', (el) => el.textContent)
  check(selected === opponentName, `${label}: the new opponent is saved and selected (${selected})`)
  const sizes = () => page.$$eval('button.cell', (cells) => cells.map((c) => { const r = c.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)] }))
  const before = await sizes()
  // measure how long the main thread is ever blocked while the bot thinks
  await page.evaluate(() => {
    window.__gaps = []
    let last = performance.now()
    const tick = () => { const now = performance.now(); window.__gaps.push(now - last); last = now; if (window.__measure) requestAnimationFrame(tick) }
    window.__measure = true
    requestAnimationFrame(tick)
    // the play-now button shows a progress ring while the bot thinks; the bot may answer quickly, so record it as it appears
    window.__ring = false
    new MutationObserver(() => { if (document.querySelector('[data-testid=think-ring]')) window.__ring = true })
      .observe(document.body, { childList: true, subtree: true })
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
  check(shares.length > 0 && shares.every((t) => /^(\d+|<1)%$/.test(t)), `${label}: the move list shows shares in percent (${shares.join(' ')})`)
  const xs = await page.$$eval('button.cell.x', (b) => b.map((e) => Number(e.dataset.cell)))
  const os = await page.$$eval('button.cell.o', (b) => b.map((e) => Number(e.dataset.cell)))
  check(xs.length === 1 && xs[0] === 40, `${label}: the human's move is on the board`)
  check(os.length === 1 && Math.floor(os[0] / 9) === 4 && os[0] !== 40, `${label}: the bot answered in sub board 4 (cell ${os[0]})`)
  check(await page.evaluate(() => window.__ring), `${label}: a progress ring showed while the bot thought`)
  check(worstGap < 250, `${label}: the page stayed responsive while the bot thought (longest frame gap ${Math.round(worstGap)} ms)`)
}

/** two people on one device: both sides move by clicking, nobody thinks, undo takes back one move */
async function passAndPlay(page) {
  await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.', null, { timeout: 20000 })
  await page.click('[data-opponent=friend]')
  await page.click('[data-testid=new-game]')
  const status = () => page.textContent('[data-testid=status]')
  check((await status()) === 'X to move.', `pass and play: X starts (${await status()})`)
  await page.click('[data-cell="40"]')
  check((await status()) === 'O to move.', 'pass and play: then it is O, not a bot')
  await page.waitForTimeout(800)
  check((await page.$$('button.cell.o')).length === 0, 'pass and play: no bot answers for O')
  await page.click('[data-cell="36"]') // O, in the centre sub board where X sent it
  const xs = (await page.$$('button.cell.x')).length, os = (await page.$$('button.cell.o')).length
  check(xs === 1 && os === 1 && (await status()) === 'X to move.', `pass and play: both moves made by clicking (${xs} X, ${os} O)`)
  check(!(await page.$('select')), 'pass and play: no "You play" choice')
  check((await page.$eval('.bar-slot', (e) => getComputedStyle(e).visibility)) === 'hidden', 'pass and play: no evaluation bar')
  await page.click('[data-testid=undo]')
  check((await page.$$('button.cell.o')).length === 0 && (await page.$$('button.cell.x')).length === 1, 'pass and play: undo takes back one move')

  // AI analysis: Nova evaluates the positions, the bar comes back, and the last move gets a verdict on the board
  await page.click('[data-testid=analysis]')
  check((await page.$eval('.bar-slot', (e) => getComputedStyle(e).visibility)) === 'visible', 'analysis: the evaluation bar is back')
  await page.waitForTimeout(2500) // a player looks at the board for a moment; Nova starts up and studies the position
  await page.click('[data-cell="36"]') // O's move, to be judged
  const pendingCell = await page.$eval('[data-testid=verdict-pending]', (d) => Number(d.closest('button').dataset.cell)).catch(() => null)
  check(pendingCell === 36, `analysis: a pulsing dot on the move while Nova judges it (cell ${pendingCell})`)
  const clicked = Date.now()
  await page.waitForSelector('[data-testid=verdict]', { timeout: 5000 })
  const firstAfter = Date.now() - clicked
  const firstRefining = await page.getAttribute('[data-testid=verdict]', 'data-refining')
  check(firstAfter < 3000 && firstRefining === 'yes', `analysis: a first verdict within ${firstAfter} ms, still being refined`)
  await page.waitForSelector('[data-testid=verdict][data-refining=no]', { timeout: 20000 })
  const settledAfter = Date.now() - clicked
  check(settledAfter < 12000, `analysis: the verdict settles when Nova stops, ${(settledAfter / 1000).toFixed(1)} s after the move (at most 8 s of thinking)`)
  const badgeCell = await page.$eval('[data-testid=verdict]', (v) => Number(v.closest('button').dataset.cell))
  const line = await page.textContent('[data-testid=analysis-line]')
  const named = ['Winning', 'Best', 'Good', 'Inaccuracy', 'Mistake', 'Blunder'].find((n) => line.includes(n))
  check(badgeCell === 36 && !!named, `analysis: the last move has a verdict on the board and in the sidebar (${line.replace(/\s+/g, ' ').trim()})`)
  // one line: the paragraph is less than two font sizes tall
  const [height, font] = await page.$eval('[data-testid=analysis-line]', (p) => [p.getBoundingClientRect().height, parseFloat(getComputedStyle(p).fontSize)])
  check(height < 2 * font, `analysis: one line of text at most (${Math.round(height)} px at ${font} px)`)
  await page.screenshot({ path: `${SHOTS}/e2e-analysis.png` })
  // a second move, made while Nova is still busy with nothing in particular: its verdict must be just as quick
  await page.waitForTimeout(1000)
  const playable = await page.$$eval('button.cell.playable', (b) => b.map((e) => Number(e.dataset.cell)))
  const second = Date.now()
  await page.click(`[data-cell="${playable[0]}"]`)
  await page.waitForFunction((c) => document.querySelector('[data-testid=verdict]')?.closest('button')?.dataset.cell === String(c), playable[0], { timeout: 5000 })
  check(Date.now() - second < 3000, `analysis: the next move gets its first verdict within ${Date.now() - second} ms`)
  await page.click('[data-testid=analysis]') // off again, so the rest of the test plays without it
  check(!(await page.$('[data-testid=verdict]')) && (await page.$eval('.bar-slot', (e) => getComputedStyle(e).visibility)) === 'hidden', 'analysis: turning it off hides the bar and the verdict')
}

/** makes a hopeless opponent and plays random moves until the game ends; the result banner must appear */
async function playToTheEnd(page) {
  await page.click('[data-opponent=milo]') // back to a bot
  await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.', null, { timeout: 20000 })
  await page.click('[data-testid=make-opponent]')
  await page.fill('[data-testid=maker-name]', 'hopeless')
  await page.click('[data-testid=maker-end-iterations]')
  await page.$eval('[data-testid=maker-iterations]', (el) => { el.value = '0'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  await page.$eval('[data-testid=maker] input[type=range]:not([data-testid])', (el) => { el.value = '100'; el.dispatchEvent(new Event('input', { bubbles: true })) })
  const iterLabel = await page.$eval('[data-testid=maker-iterations]', (el) => el.closest('label').textContent)
  check(/^100 iterations/.test(iterLabel.trim()), `the iterations slider starts at 100 (${iterLabel.trim()})`)
  await page.click('[data-testid=maker-save]')
  await page.click('[data-testid=new-game]')
  for (let i = 0; i < 60; i++) {
    await page.waitForFunction(() => ['Your move.', 'Game over.'].includes(document.querySelector('[data-testid=status]')?.textContent), null, { timeout: 20000 })
    if ((await page.textContent('[data-testid=status]')) === 'Game over.') break
    const playable = await page.$$('button.cell.playable')
    await playable[Math.floor(Math.random() * playable.length)].click()
  }
  const banner = await page.$('[data-testid=result]')
  const title = banner ? await banner.$eval('h2', (h) => h.textContent) : ''
  check(!!banner && ['You win!', 'Draw', 'hopeless wins'].includes(title), `the game over banner covers the board (${title})`)
  await page.waitForTimeout(600) // let the banner finish appearing
  await page.screenshot({ path: `${SHOTS}/e2e-result.png` })
  await page.click('[data-testid=result] button')
  check(!(await page.$('[data-testid=result]')), 'Play again clears the banner')
}

/**
 * two people on two devices (a desktop and a phone), through a Nostr relay on this machine: joining by link, moves and
 * chat both ways, a reload in the middle, a third visitor, a take-back, a rematch and leaving
 */
async function onlineGame(base) {
  const relay = await startRelay(0)
  const status = (page) => page.textContent('[data-testid=status]')
  const waitStatus = (page, text) => page.waitForFunction((t) => document.querySelector('[data-testid=status]')?.textContent === t, text, { timeout: 15000 })
  const count = (page, sel) => page.$$eval(sel, (e) => e.length)
  const contexts = []
  try {
    const hostCtx = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    const guestCtx = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
    contexts.push(hostCtx, guestCtx)
    const host = await hostCtx.newPage()
    const guest = await guestCtx.newPage()
    for (const [p, name] of [[host, 'host'], [guest, 'guest']]) p.on('pageerror', (e) => check(false, `online ${name} page error: ${e.message}`))

    // the host starts a game as X
    await host.goto(`${base.replace(/\/$/, '')}/?relays=${encodeURIComponent(relay.url)}`)
    await waitStatus(host, 'Your move.')
    await host.click('[data-opponent=online]')
    await host.waitForSelector('[data-testid=lobby]')
    check((await host.isVisible('[data-testid=lobby-host]')) && !(await host.isVisible('[data-testid=lobby-invited]')), 'online: opened from the card, the lobby offers to start a game')
    await host.fill('[data-testid=lobby-name]', 'Ann')
    await host.click('label.side:has-text("X (first)")')
    await host.click('[data-testid=lobby-host]')
    await host.waitForSelector('[data-testid=lobby-link]')
    const link = await host.inputValue('[data-testid=lobby-link]')
    const code = (await host.textContent('[data-testid=lobby-code]')).trim()
    check(/#join=[0-9A-Z]{5}-[0-9A-Z]{5}\.[0-9a-f]{16}$/.test(link) && link.includes(code), `online: the host gets a code and a link (${code})`)
    check((await status(host)) === 'Waiting for your friend to join…', 'online: the host waits for a friend')

    // the guest opens the link on a phone
    await guest.goto(link)
    await guest.waitForSelector('[data-testid=lobby]')
    check(!(await guest.evaluate(() => location.hash)), 'online: the code is taken out of the address bar')
    check((await guest.isVisible('[data-testid=lobby-invited]')) && !(await guest.$('[data-testid=lobby-host]')) && (await guest.inputValue('[data-testid=lobby-join-code]')) === code,
      'online: opened from a link, the lobby only offers to join that game (code filled in, no "start a game")')
    await guest.fill('[data-testid=lobby-name]', 'Ben')
    await guest.click('[data-testid=lobby-join]')
    await waitStatus(guest, 'Waiting for Ann…')
    await waitStatus(host, 'Your move.')
    check(!(await host.isVisible('[data-testid=lobby]')), 'online: the host\'s lobby closes when the friend joins')
    check((await guest.textContent('[data-testid=who]')).includes('Ann'), 'online: the guest sees who they play')

    // moves both ways
    await host.click('[data-cell="40"]')
    await waitStatus(guest, 'Your move.')
    check((await count(guest, 'button.cell.x')) === 1, 'online: the host\'s move appears on the guest\'s board')
    await guest.tap('[data-cell="36"]')
    await waitStatus(host, 'Your move.')
    check((await count(host, 'button.cell.o')) === 1, 'online: the guest\'s move appears on the host\'s board')
    check(await guest.isDisabled('[data-cell="37"]'), 'online: a player cannot move out of turn (the board is locked)')

    // chat both ways: typed on the desktop, a quick phrase on the phone, with an unread count there
    await host.fill('[data-testid=chat-input]', 'good luck <b>Ben</b>!')
    await host.click('[data-testid=chat-send]')
    await guest.waitForSelector('[data-testid=unread]', { timeout: 10000 })
    check((await guest.textContent('[data-testid=unread]')) === '1', 'online: the phone shows an unread message')
    await guest.tap('[data-testid=chat-button]')
    await guest.waitForSelector('[data-testid=chat-sheet]')
    const said = await guest.$eval('[data-testid=chat-sheet] [data-testid=chat-lines]', (e) => e.textContent)
    check(said.includes('good luck <b>Ben</b>!'), 'online: the message arrives, as text')
    check(!(await guest.isVisible('[data-testid=unread]')), 'online: opening the chat clears the unread count')
    await guest.getByRole('button', { name: 'Nice move' }).tap()
    await host.waitForFunction(() => document.querySelector('[data-testid=chat-lines]')?.textContent.includes('Nice move'), null, { timeout: 10000 })
    check(true, 'online: a quick phrase from the phone arrives on the desktop')
    const oneLine = (page, scope) => page.$$eval(`${scope} [data-testid=chat-phrases] button`, (b) => b.length === 4 && new Set(b.map((e) => Math.round(e.getBoundingClientRect().top))).size === 1)
    check((await oneLine(guest, '[data-testid=chat-sheet]')) && (await oneLine(host, 'aside')), 'online: four quick phrases, on one line on the phone and the desktop')
    check((await guest.getByText('Mute chat').count()) === 0, 'online: no mute switch')
    await guest.tap('.chat-sheet .close')

    // Nova's analysis: off, as the host chose; the guest asks to turn it on, and it comes on for both once the host agrees
    const barShown = (page) => page.$eval('.bar-slot', (e) => getComputedStyle(e).visibility === 'visible' && getComputedStyle(e).display !== 'none')
    check(!(await barShown(host)) && !(await barShown(guest)), 'online: no evaluation bar, as the host chose')
    await guest.tap('[data-testid=menu-button]')
    await guest.waitForFunction(() => document.querySelector('[data-testid=menu]')?.getBoundingClientRect().left === 0)
    await guest.tap('[data-testid=online-analysis]')
    await guest.tap('[data-testid=menu-close]')
    await host.waitForSelector('[data-testid=analysis-request]', { timeout: 10000 })
    check(!(await barShown(guest)), 'online: asking alone does not turn it on')
    await host.click('[data-testid=analysis-agree]')
    await host.waitForFunction(() => getComputedStyle(document.querySelector('.bar-slot')).visibility === 'visible', null, { timeout: 10000 })
    await guest.waitForFunction(() => getComputedStyle(document.querySelector('.bar-slot')).visibility === 'visible', null, { timeout: 10000 })
    check(true, 'online: once the host agrees, both players get the evaluation bar')
    await host.waitForSelector('[data-testid=verdict]', { timeout: 15000 })
    check(true, 'online: and Nova grades the last move')

    // requests fit on one line on the phone, and never hold up the game
    const free = (page) => page.$eval('button.cell:not(:disabled)', (e) => e.dataset.cell)
    const oneLineRequest = (page, id) => page.$eval(`[data-testid=${id}]`, (e) => {
      const middles = [...e.children].map((k) => { const r = k.getBoundingClientRect(); return Math.round(r.top + r.height / 2) })
      const text = e.querySelector('span')
      return Math.max(...middles) - Math.min(...middles) <= 2 && text.scrollWidth <= text.clientWidth + 1 && e.scrollWidth <= e.clientWidth + 1
    })
    await host.click('[data-testid=online-analysis]') // the host asks to turn the bar off again
    await guest.waitForSelector('[data-testid=analysis-request]', { timeout: 10000 })
    check(await oneLineRequest(guest, 'analysis-request'), `online: the evaluation bar request fits on one line on the phone ("${(await guest.textContent('[data-testid=analysis-request] span')).trim()}")`)
    check(await oneLineRequest(host, 'request-waiting'), 'online: and "Waiting for Ben to answer…" on the desktop')
    await host.click(`[data-cell="${await free(host)}"]`)
    await waitStatus(guest, 'Your move.')
    await guest.tap(`[data-cell="${await free(guest)}"]`)
    await waitStatus(host, 'Your move.')
    check(await guest.isVisible('[data-testid=analysis-request]'), 'online: a request does not block the game: both players moved while it waited')
    await guest.tap('[data-testid=analysis-decline]')
    await host.waitForFunction(() => !document.querySelector('[data-testid=request-waiting]'), null, { timeout: 10000 })
    check((await barShown(host)) && (await barShown(guest)), 'online: declined, so the evaluation bar stays on')

    // the guest reloads in the middle of the game and carries on
    await host.click(`[data-cell="${await free(host)}"]`)
    const [xs, os] = [await count(host, 'button.cell.x'), await count(host, 'button.cell.o')]
    await guest.reload()
    await waitStatus(guest, 'Your move.')
    check((await count(guest, 'button.cell.x')) === xs && (await count(guest, 'button.cell.o')) === os, 'online: after a reload the guest has the whole game back')
    await guest.tap(`[data-cell="${await free(guest)}"]`)
    await waitStatus(host, 'Your move.')
    check((await count(host, 'button.cell.o')) === os + 1, 'online: and the game goes on')

    // closing the page and opening the site's plain address (no link, no code) brings the game back too
    await guest.goto(`${base.replace(/\/$/, '')}/?relays=${encodeURIComponent(relay.url)}`)
    await waitStatus(guest, 'Waiting for Ann…')
    check((await count(guest, 'button.cell.o')) === os + 1, 'online: opening the site again, without the link, resumes the game')

    // a third person with the link is turned away
    const thirdCtx = await browser.newContext()
    contexts.push(thirdCtx)
    const third = await thirdCtx.newPage()
    await third.goto(link)
    await third.waitForSelector('[data-testid=lobby-join]')
    await third.click('[data-testid=lobby-join]')
    await third.waitForSelector('[data-testid=lobby-full]', { timeout: 15000 })
    check(true, 'online: a third visitor is told the game already has two players')

    // a take-back: the host asks, the guest allows
    await host.click(`[data-cell="${await free(host)}"]`)
    await waitStatus(guest, 'Your move.')
    const xBefore = await count(host, 'button.cell.x')
    await host.click('[data-testid=undo]')
    await guest.waitForSelector('[data-testid=undo-request]', { timeout: 10000 })
    check(await oneLineRequest(guest, 'undo-request'), `online: the take-back request fits on one line on the phone ("${(await guest.textContent('[data-testid=undo-request] span')).trim()}")`)
    await guest.tap('[data-testid=undo-allow]')
    await waitStatus(host, 'Your move.')
    check((await count(host, 'button.cell.x')) === xBefore - 1 && (await count(guest, 'button.cell.x')) === xBefore - 1, 'online: an allowed take-back removes the move on both boards')

    // a rematch: sides swap
    await host.click('[data-testid=new-game]')
    await guest.waitForSelector('[data-testid=rematch-request]', { timeout: 10000 })
    check(await oneLineRequest(guest, 'rematch-request'), `online: the rematch request fits on one line on the phone ("${(await guest.textContent('[data-testid=rematch-request] span')).trim()}")`)
    await guest.tap('[data-testid=rematch-accept]')
    await waitStatus(guest, 'Your move.')
    await waitStatus(host, 'Waiting for Ben…')
    check((await count(guest, 'button.cell.x')) === 0, 'online: a rematch starts a new game, and the guest now plays X')
    await guest.tap('[data-cell="40"]')
    await waitStatus(host, 'Your move.')
    check((await count(host, 'button.cell.x')) === 1, 'online: the new game is played the same way')
    await host.screenshot({ path: `${SHOTS}/e2e-online-host.png` })
    await guest.screenshot({ path: `${SHOTS}/e2e-online-guest.png` })

    // leaving
    host.once('dialog', (d) => d.accept())
    await host.click('[data-testid=leave]')
    await waitStatus(guest, 'Ann left the game.')
    check(true, 'online: when one player leaves, the other is told')
  } finally {
    for (const c of contexts) await c.close()
    await relay.close()
  }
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
    await passAndPlay(page)
    await playToTheEnd(page)
    const barVisible = () => page.$eval('.bar-slot', (e) => getComputedStyle(e).visibility === 'visible')
    check((await page.isChecked('[data-testid=show-bar]')) && (await barVisible()), 'against a bot the evaluation bar is on by default')
    await page.click('[data-testid=show-bar]')
    check(!(await barVisible()), 'unticking "Show evaluation bar" hides it')
    await page.click('[data-testid=show-bar]')
    check(await barVisible(), 'and ticking it shows it again')
    await playOneMove(page, 'isolated')
    // the engine's worker plus its pool (one per thread)
    check(page.workers().length >= 3, `isolated: the engine runs on a pool of Web Workers (${page.workers().length} workers)`)
    await page.reload()
    await page.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.')
    const kept = await page.$eval('.card.selected .name', (el) => el.textContent)
    check(kept === 'quick frank', `isolated: the custom opponent is still there after a reload (${kept})`)
    await page.screenshot({ path: `${SHOTS}/e2e-isolated.png` })

    // a phone: only the board, its bar and buttons on the screen; everything else is in a menu that slides in from the left
    const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true })
    phone.on('pageerror', (e) => check(false, `phone page error: ${e.message}`))
    await phone.goto(isolated.url)
    await phone.waitForFunction(() => document.querySelector('[data-testid=status]')?.textContent === 'Your move.')
    const [left, right, bottom] = await phone.$eval('.board', (e) => { const r = e.getBoundingClientRect(); return [r.left, r.right, r.bottom] })
    check(left >= 0 && right <= 390 && right - left >= 340, `phone: the board fills the width (${Math.round(left)} to ${Math.round(right)} of 390)`)
    const pageHeight = await phone.evaluate(() => document.documentElement.scrollHeight)
    check(pageHeight <= 844 && bottom < 844, `phone: nothing to scroll (page ${pageHeight} px of 844)`)
    check(!(await phone.isVisible('.card')), 'phone: the characters are hidden in the menu')
    await phone.tap('[data-testid=menu-button]')
    await phone.waitForFunction(() => document.querySelector('[data-testid=menu]')?.getBoundingClientRect().left === 0)
    const desc = await phone.$eval('[data-testid=touch-description]', (e) => getComputedStyle(e).display !== 'none' && e.textContent.trim())
    check(!!desc, `phone: the menu shows the characters and the selected one's description (${desc})`)
    await phone.tap('[data-opponent=ada]')
    await phone.waitForFunction(() => !document.querySelector('[data-testid=menu]')?.classList.contains('open'))
    check((await phone.textContent('[data-testid=who]')).includes('Ada'), 'phone: picking a character closes the menu and shows it in the top bar')
    await phone.tap('[data-testid=menu-button]')
    await phone.tap('[data-testid=scrim]', { position: { x: 370, y: 400 } })
    await phone.waitForFunction(() => !document.querySelector('[data-testid=menu]')?.classList.contains('open'))
    check(true, 'phone: tapping beside the menu closes it')
    await phone.tap('[data-cell="40"]')
    await phone.waitForFunction(() => document.querySelectorAll('button.cell.o').length === 1, null, { timeout: 20000 })
    check(true, 'phone: a move on the board gets an answer')
    await phone.screenshot({ path: `${SHOTS}/e2e-phone.png` })
    await phone.close()

    await onlineGame(isolated.url)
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
