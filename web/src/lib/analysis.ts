// Move analysis for two-player games: Nova evaluates every position, and a move is judged by how much it changed the
// mover's chances.
//
// A position's value is from the point of view of the player to move in it: the value of the move Nova likes best (its
// most visited move, or a proven result). One search per position is enough: the value before a move was computed when
// the previous move was made.

import type { Stats } from '../engine/protocol'

export interface PositionEval {
  /** 1 X to move, 2 O to move */
  toMove: number
  /** -1 (lost) to 1 (won) for the player to move */
  value: number
  /** a proven result for the player to move: 1 won, 0 drawn, -1 lost */
  proven: number | null
  /** the move Nova would play, if the game goes on */
  best: number | null
  /** false if the search was cut short (the player moved on before it finished) */
  complete: boolean
}

export interface Verdict {
  name: 'Winning' | 'Best' | 'Good' | 'Inaccuracy' | 'Mistake' | 'Blunder'
  symbol: string
  color: string
  /** how much the move lost, 0 to 2 (the value scale runs from -1 to 1) */
  loss: number
}

export function evalFromStats(stats: Stats, toMove: number, complete: boolean): PositionEval {
  const visited = stats.children.filter((c) => c.visits > 0 || c.proven !== null)
  // a proven win is the move to play whatever the visits say; otherwise the most visited move
  const winning = visited.find((c) => c.proven === 1)
  const top = winning ?? [...visited].sort((a, b) => b.visits - a.visits)[0]
  const proven = stats.proven
  const value = proven !== null ? proven : top ? (top.proven ?? top.value) : stats.rootValue
  return { toMove, value, proven, best: top?.move ?? null, complete: complete || proven !== null }
}

/** a finished game: `outcome` 1 X won, 2 O won, 3 drawn; `toMove` is whoever would move next */
export function evalTerminal(outcome: number, toMove: number): PositionEval {
  const value = outcome === 3 ? 0 : outcome === toMove ? 1 : -1
  return { toMove, value, proven: value, best: null, complete: true }
}

const VERDICTS: Record<Verdict['name'], { symbol: string; color: string }> = {
  Winning: { symbol: '!!', color: '#3b9cff' },
  Best: { symbol: '★', color: '#3f9d5a' },
  Good: { symbol: '✓', color: '#6aa84f' },
  Inaccuracy: { symbol: '?!', color: '#d6a21e' },
  Mistake: { symbol: '?', color: '#e07b39' },
  Blunder: { symbol: '??', color: '#d1495b' },
}

/** judges the move `played`, from the evaluations of the positions before and after it */
export function judge(before: PositionEval, after: PositionEval, played: number): Verdict {
  // the mover's chances before the move, and after it (the position after is evaluated for the opponent)
  const loss = Math.max(0, before.value - -after.value)
  const verdict = (name: Verdict['name']): Verdict => ({ name, ...VERDICTS[name], loss })
  if (after.proven === -1) return verdict(before.proven === 1 ? 'Best' : 'Winning') // kept, or found, a forced win
  if (before.proven === 1) return verdict('Blunder') // a forced win was thrown away
  if (played === before.best) return verdict('Best')
  if (loss < 0.08) return verdict('Good')
  if (loss < 0.2) return verdict('Inaccuracy')
  if (loss < 0.4) return verdict('Mistake')
  return verdict('Blunder')
}
