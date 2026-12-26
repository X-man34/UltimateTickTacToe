// The rules for the page: the Game class of the same Rust code the engine uses (single-threaded build, which is fine on
// the main thread because it never waits on shared memory).

import init, { Game } from './pkg/single/uttt_wasm.js'

let loaded: Promise<unknown> | null = null

export async function newGame(): Promise<Game> {
  loaded ??= init()
  await loaded
  return new Game()
}

/** the Game class, once the wasm module is loaded (for code that needs to make games without waiting) */
export async function gameClass(): Promise<typeof Game> {
  loaded ??= init()
  await loaded
  return Game
}

export type { Game }
