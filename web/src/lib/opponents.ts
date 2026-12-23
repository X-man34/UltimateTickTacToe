// Opponents: the characters of presets.json (validated to be ordered by strength, see the note in that file) and the
// player's own, made in the opponent maker and kept in the browser (localStorage).

import presetFile from './presets.json'

export type Base = 'plain' | 'bob' | 'frank'

export interface Opponent {
  id: string
  name: string
  icon: string
  /** Beginner ... Master for the characters, Custom for the player's own */
  difficulty: string
  blurb: string
  /** which search it starts from: plain search or one of the policy networks */
  base: Base
  builtIn: boolean
  /** the search budget of a character: the same strength on every device (custom opponents think for a time instead) */
  iterations?: number
  /** think time of a custom opponent; for a character, the most it may take on a slow device */
  thinkSeconds: number
  /** 0 (full strength) to 100 */
  stupidity: number
  /** search threads; 0 means "all cores but one" */
  threads: number
  /** UCB exploration constant */
  c: number
  /** how strongly the policy network steers the search (only with bob or frank) */
  policyC: number
  /** how often a playout takes or blocks a win instead of moving at random, 0 to 1 */
  rolloutHeuristic: number
  /** the most tree nodes, in millions (32 bytes each) */
  maxNodesMillions: number
}

export const DEFAULTS = { thinkSeconds: 3, stupidity: 0, threads: 0, c: 1.4, policyC: 2.5, rolloutHeuristic: 0.9, maxNodesMillions: 8 }

export const BASES: { base: Base; label: string; description: string }[] = [
  { base: 'plain', label: 'Plain search', description: 'Tree search with playouts, no neural network.' },
  { base: 'bob', label: 'bob network', description: 'Search guided by a policy network trained on 2,007 self-play games.' },
  { base: 'frank', label: 'frank network', description: 'Search guided by a policy network trained on 2,883 self-play games.' },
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
  iterations: p.iterations,
  thinkSeconds: p.maxSeconds,
  stupidity: p.stupidity,
}))

const KEY = 'uttt.opponents'

export function loadCustom(): Opponent[] {
  try {
    const list = JSON.parse(localStorage.getItem(KEY) ?? '[]') as Partial<Opponent>[]
    return list
      .filter((o) => o && o.id && o.name)
      .map((o) => ({ ...DEFAULTS, icon: ICONS[0], blurb: '', ...o, difficulty: 'Custom', builtIn: false, iterations: undefined }) as Opponent)
  } catch {
    return []
  }
}

export function saveCustom(list: Opponent[]) {
  localStorage.setItem(KEY, JSON.stringify(list.filter((o) => !o.builtIn)))
}

/** a custom opponent that starts from `from`: same network and stupidity, thinking for a time instead of a budget */
export function newOpponent(from: Opponent): Opponent {
  return {
    ...from,
    id: `custom-${Date.now().toString(36)}`,
    name: `My ${from.name}`,
    icon: ICONS[0],
    difficulty: 'Custom',
    blurb: '',
    builtIn: false,
    iterations: undefined,
    thinkSeconds: from.builtIn ? DEFAULTS.thinkSeconds : from.thinkSeconds,
  }
}

/** the threads an opponent asks for, given the machine */
export function threadsFor(o: Opponent, cores: number): number {
  return o.threads > 0 ? Math.min(o.threads, cores) : Math.max(1, cores - 1)
}
