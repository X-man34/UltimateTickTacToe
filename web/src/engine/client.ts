// The page's side of the engine: starts the worker and turns its messages into promises and callbacks.

import type { FromWorker, Stats, ThinkRequest } from './protocol'

export interface EngineInfo {
  threaded: boolean
  threads: number
}

export class EngineClient {
  private worker: Worker
  private onStats: ((stats: Stats, elapsedMs: number) => void) | null = null
  private pendingMove: { resolve: (r: { move: number; stats: Stats }) => void; reject: (e: Error) => void } | null = null
  readonly ready: Promise<EngineInfo>

  constructor(threads: number) {
    this.worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
    this.ready = new Promise((resolve, reject) => {
      this.worker.onmessage = (event: MessageEvent<FromWorker>) => {
        const msg = event.data
        switch (msg.type) {
          case 'ready':
            resolve({ threaded: msg.threaded, threads: msg.threads })
            break
          case 'stats':
            this.onStats?.(msg.stats, msg.elapsedMs)
            break
          case 'move':
            this.onStats?.(msg.stats, msg.elapsedMs)
            this.pendingMove?.resolve({ move: msg.move, stats: msg.stats })
            this.pendingMove = null
            break
          case 'error':
            reject(new Error(msg.message))
            this.pendingMove?.reject(new Error(msg.message))
            this.pendingMove = null
            break
        }
      }
    })
    this.worker.postMessage({ type: 'init', threads })
  }

  /** sets (or with null removes) the policy network */
  setPolicy(policy: ArrayBuffer | null) {
    this.worker.postMessage({ type: 'network', policy }, policy ? [policy] : [])
  }

  /** searches the position after `moves` and resolves with the move to play */
  think(request: ThinkRequest, onStats: (stats: Stats, elapsedMs: number) => void): Promise<{ move: number; stats: Stats }> {
    this.onStats = onStats
    return new Promise((resolve, reject) => {
      this.pendingMove = { resolve, reject }
      this.worker.postMessage({ type: 'think', request })
    })
  }

  /** play now: the search stops and answers with the best move so far */
  stop() {
    this.worker.postMessage({ type: 'stop' })
  }

  dispose() {
    this.worker.terminate()
  }
}
