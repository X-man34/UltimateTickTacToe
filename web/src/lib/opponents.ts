// Opponents: the characters of presets.json (validated to be ordered by strength, see the note in that file) and the
// player's own, made in the opponent maker and kept in the browser (localStorage).

import presetFile from './presets.json'
import calibration from './stupidity-calibration.json'

export type Base = 'plain' | 'bob' | 'frank' | 'eugene'
export type EndCondition = 'iterations' | 'time'

export interface Opponent {
  id: string
  name: string
  icon: string
  /** Beginner ... Master for the characters, Custom for the player's own */
  difficulty: string
  blurb: string
  /** the search method: plain search or one of the policy networks */
  base: Base
  builtIn: boolean
  /** stop after a number of iterations (the same strength on every device) or after a time */
  endCondition: EndCondition
  iterations: number
  /** with a time limit: how long to think; with iterations: the most it may take on a slow device */
  thinkSeconds: number
  /** a bot, or another person at the same device (pass and play) */
  kind?: 'bot' | 'human' | 'online'
  /** 0 (full strength) to 100 */
  stupidity: number
  /** search threads; 0 means all of them */
  threads: number
  /** UCB exploration constant */
  c: number
  /** how strongly the policy network steers the search */
  policyC: number
  /** visit-based policy exploration used by the built-in Nova preset */
  growingExploration?: number
  /** how often a playout takes or blocks a win instead of moving at random, 0 to 1 */
  rolloutHeuristic: number
  /** the most tree nodes, in millions (32 bytes each) */
  maxNodesMillions: number
}

export const DEFAULTS = { thinkSeconds: 3, stupidity: 0, threads: 0, c: 1.4, policyC: 2.5, rolloutHeuristic: 0.9, maxNodesMillions: 8 }

/** the iterations slider: 100 up to what about a minute of plain search gives on all cores (measured in the browser on a
 * 16-core machine: about 1.3 million iterations a second) */
export const MIN_ITERATIONS = 100
export const MAX_ITERATIONS = 75_000_000
/** the longest an iteration budget may take on a slow device */
export const ITERATION_TIME_CAP_SECONDS = 120

/** the search methods, weakest first; `strength` (1-3) is what the strength bars show */
export const BASES: { base: Base; label: string; strength: number; description: string }[] = [
  { base: 'plain', label: 'Default', strength: 1, description: 'Plain tree search, no neural network.' },
  { base: 'bob', label: 'Bob AI', strength: 2, description: 'Search guided by a neural network trained on 2,007 games. Stronger than Default.' },
  { base: 'frank', label: 'Frank AI', strength: 3, description: 'Search guided by a neural network trained on 2,883 games. Beats Bob AI.' },
  { base: 'eugene', label: 'Eugene AI', strength: 3, description: 'Compact policy trained on 4,000 overnight games. Guides Nova.' },
]

/** the difficulties in order, for the badge colours */
export const DIFFICULTIES = ['Beginner', 'Easy', 'Medium', 'Hard', 'Expert', 'Master']

export const ICONS = ['🛠️', '🐱', '🐶', '🐼', '🦁', '🐸', '🐙', '👾', '🧙', '🦄', '🐝', '🌵']

export const PRESETS: Opponent[] = presetFile.presets.map((p) => ({
  ...DEFAULTS,
  id: p.id,
  name: p.name,
  icon: p.icon,
  difficulty: p.difficulty,
  blurb: p.blurb,
  base: p.base as Base,
  builtIn: true,
  endCondition: 'iterations' as const,
  iterations: p.iterations,
  thinkSeconds: p.maxSeconds,
  stupidity: p.stupidity,
  policyC: p.policyC ?? DEFAULTS.policyC,
  rolloutHeuristic: p.rolloutHeuristic ?? DEFAULTS.rolloutHeuristic,
  growingExploration: p.growingExploration,
  maxNodesMillions: p.maxNodes === undefined ? DEFAULTS.maxNodesMillions : p.maxNodes / 1_000_000,
}))

/** two people taking turns on one device; the first card of the gallery */
export const FRIEND: Opponent = {
  ...DEFAULTS,
  id: 'friend',
  name: 'A friend',
  icon: '👥',
  difficulty: '2 players',
  blurb: 'Pass and play: two people take turns on this device. No engine involved.',
  base: 'plain',
  builtIn: true,
  kind: 'human',
  endCondition: 'time',
  iterations: 0,
}

/** a friend on another device, through a join link; the second card of the gallery */
export const ONLINE: Opponent = {
  ...FRIEND,
  id: 'online',
  name: 'Online friend',
  icon: '🌐',
  difficulty: 'Online',
  blurb: 'Play a friend on another device: send them a link or a code. Includes a chat.',
  kind: 'online',
}

const KEY = 'uttt.opponents'

export function loadCustom(): Opponent[] {
  try {
    const list = JSON.parse(localStorage.getItem(KEY) ?? '[]') as Partial<Opponent>[]
    return list
      .filter((o) => o && o.id && o.name)
      .map((o) => ({ ...DEFAULTS, icon: ICONS[0], blurb: '', endCondition: 'time', iterations: 100_000, ...o, difficulty: 'Custom', builtIn: false }) as Opponent)
  } catch {
    return []
  }
}

export function saveCustom(list: Opponent[]) {
  localStorage.setItem(KEY, JSON.stringify(list.filter((o) => !o.builtIn)))
}

/** a custom opponent that starts from `from` (same search method, budget and stupidity) */
export function newOpponent(from: Opponent): Opponent {
  if (from.kind === 'human') from = PRESETS[2]
  return {
    ...from,
    id: `custom-${Date.now().toString(36)}`,
    name: `My ${from.name}`,
    icon: ICONS[0],
    difficulty: 'Custom',
    blurb: '',
    builtIn: false,
    thinkSeconds: from.builtIn ? DEFAULTS.thinkSeconds : from.thinkSeconds,
  }
}

/** the threads an opponent asks for, given the machine (0 = all of them) */
export function threadsFor(o: Opponent, cores: number): number {
  return o.threads > 0 ? Math.min(o.threads, cores) : cores
}

/** Search settings sent by both the bot and analysis paths. */
export function searchSettings(o: Opponent) {
  return {
    c: o.c,
    policyC: o.policyC,
    rolloutHeuristic: o.rolloutHeuristic,
    ...(o.builtIn && o.growingExploration !== undefined ? { growingExploration: o.growingExploration } : {}),
    maxNodes: Math.round(o.maxNodesMillions * 1_000_000),
  }
}

/** what the engine is asked: a budget of iterations (with a time cap) or a time */
export function budget(o: Opponent): { iterations?: number; timeMs: number } {
  if (o.endCondition === 'iterations') {
    return { iterations: o.iterations, timeMs: (o.builtIn ? o.thinkSeconds : ITERATION_TIME_CAP_SECONDS) * 1000 }
  }
  return { timeMs: o.thinkSeconds * 1000 }
}

/** a short description of an opponent, for its tooltip */
export function describe(o: Opponent): string {
  if (o.blurb) return o.blurb
  const method = BASES.find((b) => b.base === o.base)?.label ?? o.base
  const limit = o.endCondition === 'iterations' ? `${formatCount(o.iterations)} iterations a move` : `${o.thinkSeconds} s a move`
  return `${method}, ${limit}${o.stupidity ? `, stupidity ${o.stupidity}` : ''}.`
}

export function formatCount(n: number): string {
  if (n >= 1_000_000) return `${+(n / 1_000_000).toFixed(n >= 10_000_000 ? 0 : 1)} million`
  if (n >= 10_000) return `${Math.round(n / 1000)}k`
  return n.toLocaleString('en')
}

/** the measured strength curve of the stupidity slider (tools/calibrate_stupidity.sh), smoothed: score against the same bot at
 * full strength, 0 to 1, never rising with the slider; stupidity 0 is an even match by definition */
const STRENGTH: [number, number][] = (() => {
  const points = calibration.points.map((p) => [p.stupidity, p.score] as [number, number]).sort((a, b) => a[0] - b[0])
  const curve: [number, number][] = [[0, 0.5]]
  for (const [s, score] of points) {
    if (s === 0) continue
    curve.push([s, Math.min(score, curve[curve.length - 1][1])])
  }
  return curve
})()

/** how a bot at this stupidity fares against itself at 0, as a share of points (about, rounded to 5%) */
export function strengthAt(stupidity: number): number {
  for (let i = 1; i < STRENGTH.length; i++) {
    const [s0, v0] = STRENGTH[i - 1]
    const [s1, v1] = STRENGTH[i]
    if (stupidity <= s1) return v0 + ((stupidity - s0) / (s1 - s0)) * (v1 - v0)
  }
  return STRENGTH[STRENGTH.length - 1][1]
}
