// The engine's home: a dedicated worker, so the page never waits for the search.
//
// With cross-origin isolation (SharedArrayBuffer) and more than one thread it loads the threaded build and starts a pool
// of that many Web Workers sharing one search tree; otherwise the single-threaded build, which searches here in slices
// between messages. Either way this worker's event loop stays free: it reports statistics about five times a second,
// keeps the time limit and handles "stop" (play now).

import type { FromWorker, Stats, ToWorker } from './protocol'

interface EngineLike {
  setPolicy(bytes?: Uint8Array): void
  start(request: string, threads: number): void
  step(iterations: number): boolean
  stop(): void
  running(): boolean
  stats(): string
  bestMove(): number
}

let engine: EngineLike | null = null
let threaded = false
let threads = 1
let thinking = false
let stopRequested = false

const post = (message: FromWorker) => (self as unknown as Worker).postMessage(message)

async function init(wanted: number) {
  if (wanted > 1 && self.crossOriginIsolated) {
    const mod = await import('./pkg/threads/uttt_wasm.js')
    await mod.default()
    await mod.initThreadPool(wanted)
    engine = new mod.Engine()
    threaded = true
    threads = wanted
  } else {
    const mod = await import('./pkg/single/uttt_wasm.js')
    await mod.default()
    engine = new mod.Engine()
    threaded = false
    threads = 1
  }
  post({ type: 'ready', threaded, threads })
}

function think(request: unknown, timeMs: number) {
  const e = engine!
  e.start(JSON.stringify(request), threads)
  thinking = true
  stopRequested = false
  const started = performance.now()
  let lastReport = 0
  const tick = () => {
    const now = performance.now()
    // single-threaded: search here in slices of about 20 ms; threaded: the pool searches, this thread just watches
    const more = threaded ? e.running() : e.step(3000)
    if (now - lastReport > 200) {
      lastReport = now
      post({ type: 'stats', stats: JSON.parse(e.stats()) as Stats, elapsedMs: now - started })
    }
    if (stopRequested || now - started >= timeMs || !more) {
      e.stop()
      const finish = () => {
        if (threaded && e.running()) {
          setTimeout(finish, 1)
          return
        }
        thinking = false
        post({ type: 'move', move: e.bestMove(), stats: JSON.parse(e.stats()) as Stats, elapsedMs: performance.now() - started })
      }
      finish()
      return
    }
    setTimeout(tick, threaded ? 20 : 0)
  }
  tick()
}

self.onmessage = async (event: MessageEvent<ToWorker>) => {
  const msg = event.data
  try {
    switch (msg.type) {
      case 'init':
        await init(msg.threads)
        break
      case 'network':
        engine!.setPolicy(msg.policy ? new Uint8Array(msg.policy) : undefined)
        break
      case 'think': {
        const { timeMs, ...rest } = msg.request
        think({ maxNodes: 8_000_000, ...rest, seed: rest.seed ?? Math.floor(Math.random() * 2 ** 31) }, timeMs)
        break
      }
      case 'stop':
        if (thinking) stopRequested = true
        break
    }
  } catch (err) {
    thinking = false
    post({ type: 'error', message: String(err) })
  }
}
