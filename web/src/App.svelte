<script lang="ts">
  import { onMount } from 'svelte'
  import Board from './lib/Board.svelte'
  import EvalBar from './lib/EvalBar.svelte'
  import OpponentMaker from './lib/OpponentMaker.svelte'
  import OpponentPicker from './lib/OpponentPicker.svelte'
  import { PRESETS, loadCustom, newOpponent, saveCustom, threadsFor, type Opponent } from './lib/opponents'
  import { EngineClient } from './engine/client'
  import type { Stats } from './engine/protocol'
  import { newGame, type Game } from './engine/rules'

  const cores = Math.max(1, navigator.hardwareConcurrency || 1)
  const isolated = self.crossOriginIsolated

  // theme: dark unless the player chose otherwise
  type Theme = 'dark' | 'light' | 'system'
  let theme = $state<Theme>((localStorage.getItem('uttt.theme') as Theme) || 'dark')
  $effect(() => {
    localStorage.setItem('uttt.theme', theme)
    const dark = theme === 'dark' || (theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches)
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  })

  // opponents
  let custom = $state<Opponent[]>(loadCustom())
  const opponents = $derived([...PRESETS, ...custom])
  // Milo (Medium) for a first visit
  let opponentId = $state(localStorage.getItem('uttt.opponent') || 'milo')
  const opponent = $derived(opponents.find((o) => o.id === opponentId) ?? PRESETS[2])
  $effect(() => localStorage.setItem('uttt.opponent', opponentId))
  let editing = $state<Opponent | null>(null)

  let humanSide = $state<1 | 2>(1)

  // game
  let game: Game | null = null
  let cells = $state<number[]>(Array(81).fill(0))
  let subBoards = $state<number[]>(Array(9).fill(0))
  let active = $state(511)
  let legal = $state(new Set<number>())
  let toMove = $state(1)
  let outcome = $state(0)
  let moves = $state<number[]>([])

  // engine
  let client: EngineClient | null = null
  let clientThreads = 0
  let clientBase = ''
  let thinking = $state(false)
  let stats = $state<Stats | null>(null)
  let statsSide = $state(2) // who was to move when the stats were made
  let error = $state('')
  let highlight = $state<number | null>(null)

  function refresh() {
    if (!game) return
    cells = Array.from(game.cells())
    subBoards = Array.from(game.subBoards())
    active = game.active()
    legal = new Set(game.legal())
    toMove = game.toMove()
    outcome = game.outcome()
    moves = Array.from(game.moves())
  }

  async function ensureEngine(o: Opponent) {
    const threads = threadsFor(o, cores)
    if (!client || clientThreads !== threads) {
      client?.dispose()
      client = new EngineClient(threads)
      clientThreads = threads
      clientBase = ''
      await client.ready
    }
    if (clientBase !== o.base) {
      client.setPolicy(o.base === 'plain' ? null : await (await fetch(`networks/${o.base}/policy.uttn`)).arrayBuffer())
      clientBase = o.base
    }
  }

  async function botMove() {
    if (!game || outcome !== 0 || toMove === humanSide || thinking) return
    const o = opponent
    thinking = true
    error = ''
    try {
      await ensureEngine(o)
      statsSide = toMove
      const request = {
        moves: Array.from(game.moves()),
        // a character searches a fixed budget (its strength on every device) within its time cap; a custom one thinks for a time
        timeMs: o.thinkSeconds * 1000,
        iterations: o.iterations,
        stupidity: o.stupidity,
        c: o.c,
        policyC: o.policyC,
        rolloutHeuristic: o.rolloutHeuristic,
        maxNodes: Math.round(o.maxNodesMillions * 1_000_000),
      }
      const { move } = await client!.think(request, (s) => (stats = s))
      game.play(move)
      refresh()
    } catch (e) {
      error = String(e)
    } finally {
      thinking = false
    }
  }

  function play(cell: number) {
    if (!game || thinking || toMove !== humanSide || !game.play(cell)) return
    refresh()
    void botMove()
  }

  async function restart() {
    client?.stop()
    game = await newGame()
    stats = null
    refresh()
    void botMove()
  }

  function undo() {
    if (!game || thinking) return
    do {
      if (!game.undo()) break
    } while (game.toMove() !== humanSide)
    stats = null
    refresh()
  }

  function saveOpponent(o: Opponent) {
    custom = custom.some((c) => c.id === o.id) ? custom.map((c) => (c.id === o.id ? o : c)) : [...custom, o]
    saveCustom(custom)
    opponentId = o.id
    editing = null
  }

  function deleteOpponent(o: Opponent) {
    custom = custom.filter((c) => c.id !== o.id)
    saveCustom(custom)
    if (opponentId === o.id) opponentId = PRESETS[2].id
    editing = null
  }

  onMount(restart)

  // the evaluation for the bar, from X's point of view (the stats are from the point of view of the side that was to move)
  const xValue = $derived(stats ? (statsSide === 1 ? stats.rootValue : -stats.rootValue) : 0)
  const xProven = $derived(stats?.proven == null ? null : statsSide === 1 ? stats.proven : -stats.proven)
  const totalVisits = $derived(stats ? stats.children.reduce((sum, c) => sum + c.visits, 0) : 0)
  const topMoves = $derived(stats ? [...stats.children].sort((a, b) => b.visits - a.visits).slice(0, 5) : [])
  const hints = $derived.by(() => {
    const map = new Map<number, number>()
    if (thinking && stats) {
      const best = topMoves[0]?.visits || 1
      for (const c of topMoves) map.set(c.move, c.visits / best)
    }
    return map
  })
  const status = $derived.by(() => {
    if (outcome === 3) return 'Draw.'
    if (outcome !== 0) return outcome === humanSide ? 'You win!' : `${opponent.name} wins.`
    if (thinking) return `${opponent.name} is thinking…`
    return toMove === humanSide ? 'Your move.' : `${opponent.name} to move.`
  })

  // positions on a 3x3 grid, for naming moves: the sub board, then the cell inside it
  const PLACES = ['top left', 'top', 'top right', 'left', 'centre', 'right', 'bottom left', 'bottom', 'bottom right']
</script>

<main>
  <header>
    <h1>Ultimate Tic Tac Toe</h1>
    <div class="theme" role="group" aria-label="Colour theme">
      {#each ['dark', 'light', 'system'] as t}
        <button class={{ on: theme === t }} onclick={() => (theme = t as Theme)}>{t[0].toUpperCase() + t.slice(1)}</button>
      {/each}
    </div>
  </header>
  <p class="status" data-testid="status">{status}</p>

  <div class="layout">
    <div class="play-area">
      <EvalBar {xValue} proven={xProven} />
      <Board {cells} {subBoards} {active} {legal} {hints} {highlight} lastMove={moves.at(-1) ?? null} disabled={thinking || toMove !== humanSide || outcome !== 0} onplay={play} />
    </div>

    <aside>
      <section>
        <h2 class="heading">Choose your opponent</h2>
        <OpponentPicker {opponents} selected={opponentId} disabled={thinking} onselect={(id) => (opponentId = id)} onmake={() => (editing = newOpponent(opponent))} />
        <p class="summary" data-testid="opponent-summary">
          <strong>{opponent.icon} {opponent.name}</strong> –
          {opponent.blurb || `${opponent.base === 'plain' ? 'plain search' : `${opponent.base}'s network`}, ${opponent.thinkSeconds} s a move${opponent.stupidity ? `, stupidity ${opponent.stupidity}` : ''}.`}
          {#if !opponent.builtIn}<button class="link" onclick={() => (editing = opponent)} disabled={thinking} data-testid="edit-opponent">Edit</button>{/if}
        </p>
        <label>You play
          <select bind:value={humanSide} onchange={restart} disabled={thinking}>
            <option value={1}>X (first)</option>
            <option value={2}>O (second)</option>
          </select>
        </label>
        <div class="buttons">
          <button onclick={restart}>New game</button>
          <button onclick={undo} disabled={thinking || moves.length === 0}>Undo</button>
          <button onclick={() => client?.stop()} disabled={!thinking}>Play now</button>
        </div>
      </section>

      <section data-testid="engine">
        {#if xProven === 1}<p class="proof">X has a forced win.</p>{/if}
        {#if xProven === -1}<p class="proof">O has a forced win.</p>{/if}
        {#if topMoves.length}
          <table>
            <thead><tr><th>{thinking ? 'Considering' : 'It considered'}</th><th class="num">share</th></tr></thead>
            <tbody>
              {#each topMoves as c}
                <tr onmouseenter={() => (highlight = c.move)} onmouseleave={() => (highlight = null)}>
                  <td>{PLACES[Math.floor(c.move / 9)]} board → {PLACES[c.move % 9]}</td>
                  <td class="num">{totalVisits ? Math.round((100 * c.visits) / totalVisits) : 0}%</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
        {#if error}<p class="error">{error}</p>{/if}
      </section>
    </aside>
  </div>
</main>

{#if editing}
  <OpponentMaker opponent={editing} isNew={!custom.some((c) => c.id === editing?.id)} {cores} {isolated} onsave={saveOpponent} ondelete={deleteOpponent} oncancel={() => (editing = null)} />
{/if}

<style>
  main { display: flex; flex-direction: column; align-items: center; gap: 8px; padding: 16px; }
  header { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; justify-content: center; }
  h1 { margin: 0; font-size: 1.6rem; }
  .theme { display: flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
  .theme button { border: none; border-radius: 0; padding: 4px 10px; font-size: 0.8rem; background: var(--cell); }
  .theme button.on { background: var(--accent); color: white; }
  .status { margin: 0; font-weight: 600; min-height: 1.4em; }
  .layout { display: flex; flex-wrap: wrap; gap: 24px; justify-content: center; align-items: flex-start; }
  .play-area { display: flex; gap: 10px; align-items: stretch; }
  aside { width: min(92vw, 320px); display: flex; flex-direction: column; gap: 18px; }
  section { display: flex; flex-direction: column; gap: 10px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }
  .heading { margin: 0; font-size: 0.95rem; }
  .summary { margin: 0; font-size: 0.85rem; line-height: 1.4; }
  .summary strong { font-weight: 700; }
  .link { border: none; background: none; padding: 0 0 0 4px; color: var(--accent); cursor: pointer; font-size: 0.85rem; }
  .buttons { display: flex; gap: 8px; }
  button, select { font: inherit; padding: 6px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); }
  button { cursor: pointer; }
  button:disabled { cursor: default; opacity: 0.5; }
  .proof { font-weight: 600; color: var(--accent); margin: 0; }
  .error { color: var(--x); }
  table { width: 100%; font-size: 0.88rem; border-collapse: collapse; }
  th, td { text-align: left; padding: 4px 6px; }
  th { font-weight: 600; opacity: 0.7; }
  tbody tr { cursor: default; }
  tbody tr:hover { background: var(--cell-hover); }
  .num { text-align: right; }
</style>
