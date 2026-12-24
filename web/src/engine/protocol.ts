// Messages between the page and the engine worker.

/** what the search reports, in the uttt-cli answer format */
export interface Stats {
  iterations: number
  depth: number
  /** the average result for the player to move, -1 to 1 */
  rootValue: number
  /** 1 won, 0 drawn, -1 lost (for the player to move), or null */
  proven: number | null
  nodes: number
  treeFull: boolean
  settled: boolean
  pv: number[]
  children: { move: number; visits: number; value: number; proven: number | null; prior: number | null }[]
}

export interface ThinkRequest {
  /** the moves of the game so far (cell indices) */
  moves: number[]
  timeMs: number
  stupidity?: number
  seed?: number
  c?: number
  policyC?: number
  growingExploration?: number
  rolloutHeuristic?: number
  maxNodes?: number
  /** stop after this many iterations (with timeMs as a cap) */
  iterations?: number
}

export type ToWorker =
  | { type: 'init'; threads: number }
  | { type: 'network'; policy: ArrayBuffer | null }
  | { type: 'think'; request: ThinkRequest }
  | { type: 'stop' }

export type FromWorker =
  | { type: 'ready'; threaded: boolean; threads: number }
  | { type: 'stats'; stats: Stats; elapsedMs: number }
  | { type: 'move'; move: number; stats: Stats; elapsedMs: number }
  | { type: 'error'; message: string }
