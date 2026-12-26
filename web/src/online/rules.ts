// The game rules for an online room: the same wasm Game the board uses, replaying a move list to check it.

import type { Game } from '../engine/rules'
import type { Rules } from './room'

/** rules from a way to make a fresh Game (the wasm module must be loaded) */
export function wasmRules(make: () => Game): Rules {
  return {
    valid(moves) {
      const game = make()
      try {
        return moves.every((cell) => game.play(cell))
      } finally {
        game.free()
      }
    },
  }
}
