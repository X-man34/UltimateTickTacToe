<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import Board from './lib/Board.svelte'
  import EvalBar from './lib/EvalBar.svelte'
  import OpponentMaker from './lib/OpponentMaker.svelte'
  import OpponentPicker from './lib/OpponentPicker.svelte'
  import { FRIEND, PRESETS, budget, describe, loadCustom, newOpponent, saveCustom, threadsFor, type Opponent } from './lib/opponents'
  import { EngineClient } from './engine/client'
  import type { Stats } from './engine/protocol'
  import { newGame, type Game } from './engine/rules'
  import { evalFromStats, evalTerminal, judge, type PositionEval } from './lib/analysis'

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
  const opponents = $derived([FRIEND, ...PRESETS, ...custom])
  // Milo (Medium) for a first visit
  let opponentId = $state(localStorage.getItem('uttt.opponent') || 'milo')
  const opponent = $derived(opponents.find((o) => o.id === opponentId) ?? PRESETS[2])
  $effect(() => localStorage.setItem('uttt.opponent', opponentId))
  /** pass and play: both sides are people at this device */
  const vsHuman = $derived(opponent.kind === 'human')
  // switching to a bot in the middle of a game: it takes over the side that is not the player's
  $effect(() => {
    void opponentId // runs when the opponent changes, and only then
    untrack(() => {
      if (!vsHuman) void botMove()
    })
  })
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
  /** the opponent of the game that just ended, for the banner */
  let finishedAgainst = $state<Opponent | null>(null)

  // engine
  let client: EngineClient | null = null
  let clientThreads = 0
  let clientBase = ''
  let thinking = $state(false)
  /** how far the bot's search is, 0 to 1: its iteration budget or its time limit, whichever is further along */
  let progress = $state(0)
  let stats = $state<Stats | null>(null)
  let statsSide = $state(2) // who was to move when the stats were made
  let error = $state('')
  let highlight = $state<number | null>(null)

  // positions on a 3x3 grid, for naming moves: the sub board, then the cell inside it
  const PLACES = ['top left', 'top', 'top right', 'left', 'centre', 'right', 'bottom left', 'bottom', 'bottom right']

  // AI analysis of two-player games: Nova evaluates every position and judges the last move
  const NOVA = PRESETS.find((p) => p.id === 'nova')!
  let analysisOn = $state(localStorage.getItem('uttt.analysis') === '1')
  $effect(() => localStorage.setItem('uttt.analysis', analysisOn ? '1' : '0'))
  const analysing = $derived(vsHuman && analysisOn)
  /** the most Nova thinks about a position; its verdict shows at once and sharpens while it thinks */
  const ANALYSIS_SECONDS = 8
  /** a live evaluation is shown once the search has done this many iterations (a few milliseconds) */
  const MIN_LIVE_ITERATIONS = 2000
  // against a bot: the evaluation bar can be switched off
  let showBar = $state(localStorage.getItem('uttt.showBar') !== '0')
  $effect(() => localStorage.setItem('uttt.showBar', showBar ? '1' : '0'))
  /** evaluations by position (the moves that lead to it, comma separated) */
  let evals = $state<Record<string, PositionEval>>({})
  /** the evaluation of the position being searched, while it is searched */
  let liveEval = $state<{ key: string; eval: PositionEval } | null>(null)
  let analysingKey = $state<string | null>(null)
  /** the position the player is looking at, or null to stop */
  let wanted: string | null = null
  let analysisLoop: Promise<void> | null = null
  let interrupted = false
  const keyOf = (list: number[]) => list.join(',')
  const parentOf = (key: string) => (key ? keyOf(key.split(',').map(Number).slice(0, -1)) : null)

  /** what to analyse next: the current position, then the one before it (needed to judge the last move) */
  function nextTarget(): string | null {
    if (wanted === null) return null
    if (!evals[wanted]?.complete) return wanted
    const before = parentOf(wanted)
    return before !== null && !evals[before] ? before : null
  }

  function requestAnalysis(key: string) {
    wanted = key
    // the new position comes first: a search of another one stops and keeps what it found so far
    if (analysisLoop) {
      if (analysingKey !== null && analysingKey !== key) {
        interrupted = true
        client?.stop()
      }
      return
    }
    analysisLoop = analysisWork().finally(() => (analysisLoop = null))
  }

  async function analysisWork() {
    for (let key = nextTarget(); key !== null; key = nextTarget()) {
      const list = key ? key.split(',').map(Number) : []
      const side = list.length % 2 === 0 ? 1 : 2
      if (key === keyOf(moves) && outcome !== 0) {
        evals = { ...evals, [key]: evalTerminal(outcome, side) }
        continue
      }
      analysingKey = key
      interrupted = false
      try {
        await ensureEngine(NOVA)
        // Nova's network and search budget, but at most ANALYSIS_SECONDS; the evaluation is shown live while it grows
        const request = { moves: list, iterations: NOVA.iterations, timeMs: ANALYSIS_SECONDS * 1000, c: NOVA.c, policyC: NOVA.policyC, rolloutHeuristic: NOVA.rolloutHeuristic, maxNodes: Math.round(NOVA.maxNodesMillions * 1_000_000) }
        const { stats: result } = await client!.think(request, (live) => {
          if (live.iterations >= MIN_LIVE_ITERATIONS || live.proven !== null) liveEval = { key: key!, eval: evalFromStats(live, side, false) }
        })
        // an evaluation cut short almost at once says nothing; leave it out so the position is analysed again later
        if (result.iterations >= MIN_LIVE_ITERATIONS || result.proven !== null) {
          evals = { ...evals, [key]: evalFromStats(result, side, !interrupted) }
        }
      } catch (e) {
        error = String(e)
        wanted = null
      } finally {
        analysingKey = null
      }
    }
  }

  async function stopAnalysis() {
    wanted = null
    if (analysisLoop) {
      interrupted = true
      client?.stop()
      await analysisLoop
    }
  }

  // analyse whenever the position changes while analysis is on; stop when it is turned off or a bot takes over
  $effect(() => {
    const key = keyOf(moves)
    if (analysing) untrack(() => requestAnalysis(key))
    else untrack(() => void stopAnalysis())
  })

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
    if (!game || outcome !== 0 || toMove === humanSide || thinking || opponent.kind === 'human') return
    const o = opponent
    thinking = true
    error = ''
    try {
      await stopAnalysis() // the engine is the bot's now
      await ensureEngine(o)
      statsSide = toMove
      const request = {
        moves: Array.from(game.moves()),
        ...budget(o),
        stupidity: o.stupidity,
        c: o.c,
        policyC: o.policyC,
        rolloutHeuristic: o.rolloutHeuristic,
        maxNodes: Math.round(o.maxNodesMillions * 1_000_000),
      }
      progress = 0
      const { move } = await client!.think(request, (s, ms) => {
        stats = s
        const byTime = ms / request.timeMs
        const byIterations = request.iterations ? s.iterations / request.iterations : 0
        progress = s.settled ? 1 : Math.min(1, Math.max(byTime, byIterations))
      })
      game.play(move)
      refresh()
      if (outcome !== 0) finishedAgainst = o
    } catch (e) {
      error = String(e)
    } finally {
      thinking = false
    }
  }

  function play(cell: number) {
    if (!game || thinking || (!vsHuman && toMove !== humanSide) || !game.play(cell)) return
    refresh()
    if (outcome !== 0) {
      finishedAgainst = opponent
      return
    }
    void botMove()
  }

  async function restart() {
    client?.stop()
    await stopAnalysis()
    evals = {}
    liveEval = null
    game = await newGame()
    stats = null
    finishedAgainst = null
    refresh()
    void botMove()
  }

  function undo() {
    if (!game || thinking) return
    // against a bot: back to the player's last turn; between two people: one move
    do {
      if (!game.undo()) break
    } while (!vsHuman && game.toMove() !== humanSide)
    stats = null
    finishedAgainst = null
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
  const botXValue = $derived(stats ? (statsSide === 1 ? stats.rootValue : -stats.rootValue) : 0)
  const botXProven = $derived(stats?.proven == null ? null : statsSide === 1 ? stats.proven : -stats.proven)
  // with analysis on, the bar shows Nova's view of the current position (live while it searches)
  const currentKey = $derived(keyOf(moves))
  const currentEval = $derived(evals[currentKey] ?? (liveEval?.key === currentKey ? liveEval.eval : null))
  const forX = (value: number, side: number) => (side === 1 ? value : -value)
  const xValue = $derived(analysing ? (currentEval ? forX(currentEval.value, currentEval.toMove) : 0) : botXValue)
  const xProven = $derived(analysing ? (currentEval?.proven == null ? null : forX(currentEval.proven, currentEval.toMove)) : botXProven)
  // the verdict on the last move, once both positions are evaluated
  /** the evaluation of a position: finished, or the live one while Nova is still thinking about it */
  const evalOf = (key: string) => evals[key] ?? (liveEval?.key === key ? liveEval.eval : null)
  // the verdict on the last move: shown as soon as both positions have a first evaluation, sharpened while Nova thinks
  const verdict = $derived.by(() => {
    if (!analysing || moves.length === 0) return null
    const before = evalOf(keyOf(moves.slice(0, -1)))
    const after = evalOf(currentKey)
    if (!before || !after) return null
    const settled = !!evals[keyOf(moves.slice(0, -1))] && !!evals[currentKey]
    return { ...judge(before, after, moves.at(-1)!), mover: before.toMove, best: before.best, settled }
  })
  // the badge on the last move: the verdict, or a pulsing dot while Nova works it out
  const lastMoveMark = $derived.by(() => {
    if (!analysing || moves.length === 0) return null
    if (!verdict) return { symbol: '', color: '', label: 'Nova is analysing this move', pending: true }
    const better = verdict.name !== 'Best' && verdict.name !== 'Winning' && verdict.best !== null
    return {
      symbol: verdict.symbol,
      color: verdict.color,
      label: verdict.name + (better ? ` – Nova preferred ${PLACES[Math.floor(verdict.best! / 9)]} board → ${PLACES[verdict.best! % 9]}` : '') + (verdict.settled ? '' : ' (still thinking)'),
      refining: !verdict.settled,
    }
  })
  const totalVisits = $derived(stats ? stats.children.reduce((sum, c) => sum + c.visits, 0) : 0)
  const topMoves = $derived(stats ? stats.children.filter((c) => c.visits > 0).sort((a, b) => b.visits - a.visits).slice(0, 5) : [])
  const hints = $derived.by(() => {
    const map = new Map<number, number>()
    if (thinking && stats) {
      const best = topMoves[0]?.visits || 1
      for (const c of topMoves) map.set(c.move, c.visits / best)
    }
    return map
  })
  const status = $derived.by(() => {
    if (outcome !== 0) return 'Game over.'
    if (vsHuman) return toMove === 1 ? 'X to move.' : 'O to move.'
    if (thinking) return `${opponent.name} is thinking… ${Math.round(progress * 100)}%`
    return toMove === humanSide ? 'Your move.' : `${opponent.name} to move.`
  })
  // the game over banner
  const result = $derived.by(() => {
    if (outcome === 0) return null
    const o = finishedAgainst ?? opponent
    if (o.kind === 'human') {
      if (outcome === 3) return { kind: 'draw', title: 'Draw', detail: 'Evenly matched.' }
      return { kind: 'win', title: outcome === 1 ? 'X wins!' : 'O wins!', detail: `Well played, ${outcome === 1 ? 'X' : 'O'}.` }
    }
    if (outcome === 3) return { kind: 'draw', title: 'Draw', detail: `Nobody beat ${o.icon} ${o.name} this time.` }
    if (outcome === humanSide) return { kind: 'win', title: 'You win!', detail: `You beat ${o.icon} ${o.name} (${o.difficulty}).` }
    return { kind: 'loss', title: `${o.name} wins`, detail: `${o.icon} ${o.name} (${o.difficulty}) got you this time.` }
  })

  const share = (visits: number) => {
    const percent = totalVisits ? (100 * visits) / totalVisits : 0
    return percent > 0 && percent < 0.5 ? '<1%' : `${Math.round(percent)}%`
  }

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
      <div class="bar-slot" style:visibility={(vsHuman ? analysisOn : showBar) ? 'visible' : 'hidden'}><EvalBar {xValue} proven={xProven} /></div>
      <div class="board-column">
        <div class="board-wrap">
          <Board {cells} {subBoards} {active} {legal} {hints} {highlight} mark={lastMoveMark} lastMove={moves.at(-1) ?? null} disabled={thinking || (!vsHuman && toMove !== humanSide) || outcome !== 0} onplay={play} />
          {#if result}
            <div class={['result', result.kind]} role="alert" data-testid="result">
              <div class="result-card">
                <div class="result-icon" aria-hidden="true">{result.kind === 'win' ? '🏆' : result.kind === 'draw' ? '🤝' : (finishedAgainst ?? opponent).icon}</div>
                <h2>{result.title}</h2>
                <p>{result.detail}</p>
                <button class="primary" onclick={restart}>Play again</button>
              </div>
            </div>
          {/if}
        </div>
        <div class="controls">
          <button class="round" onclick={undo} disabled={thinking || moves.length === 0} title="Undo" aria-label="Undo" data-testid="undo">↺</button>
          <button class="new-game" onclick={restart} data-testid="new-game">New game</button>
          <button class="round play-now" onclick={() => client?.stop()} disabled={!thinking} title="Play now" aria-label="Play now" data-testid="play-now">
            {#if thinking}
              <!-- the ring fills as the bot's search goes on -->
              <svg class="ring" viewBox="0 0 46 46" aria-hidden="true">
                <circle cx="23" cy="23" r="21" pathLength="100" class="track" />
                <circle cx="23" cy="23" r="21" pathLength="100" class="fill" style:stroke-dashoffset={100 - progress * 100} data-testid="think-ring" />
              </svg>
            {/if}
            ↻
          </button>
        </div>
      </div>
    </div>

    <aside>
      <section>
        <h2 class="heading">Choose your opponent</h2>
        <OpponentPicker
          {opponents}
          selected={opponentId}
          disabled={thinking}
          onselect={(id) => (opponentId = id)}
          onedit={(id) => (editing = custom.find((c) => c.id === id) ?? null)}
          onmake={() => (editing = newOpponent(opponent))}
        />
        <p class="touch-description" data-testid="touch-description">{opponent.icon} <strong>{opponent.name}</strong> – {describe(opponent)}</p>
        {#if vsHuman}
          <label class="check"><input type="checkbox" bind:checked={analysisOn} data-testid="analysis" /> AI analysis (Nova)</label>
          {#if analysing && verdict}
            <p class="analysis" data-testid="analysis-line" title={lastMoveMark?.label}>
              Last move ({verdict.mover === 1 ? 'X' : 'O'}): <strong style:color={verdict.color}>{verdict.symbol} {verdict.name}</strong>
            </p>
          {/if}
        {:else}
          <label class="check"><input type="checkbox" bind:checked={showBar} data-testid="show-bar" /> Show evaluation bar</label>
          <label>You play
            <select bind:value={humanSide} onchange={restart} disabled={thinking}>
              <option value={1}>X (first)</option>
              <option value={2}>O (second)</option>
            </select>
          </label>
        {/if}
      </section>

      <section data-testid="engine">
        {#if topMoves.length && !vsHuman}
          <table>
            <thead><tr><th>{thinking ? 'Considering' : 'It considered'}</th><th class="num">share</th></tr></thead>
            <tbody>
              {#each topMoves as c}
                <tr onmouseenter={() => (highlight = c.move)} onmouseleave={() => (highlight = null)}>
                  <td>{PLACES[Math.floor(c.move / 9)]} board → {PLACES[c.move % 9]}</td>
                  <td class="num">{share(c.visits)}</td>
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
  .play-area { display: flex; gap: 10px; align-items: flex-start; }
  /* the bar is as tall as the board, not the board plus its buttons */
  .bar-slot { display: flex; align-self: stretch; margin-bottom: 58px; }
  .board-column { display: flex; flex-direction: column; gap: 12px; }
  .board-wrap { position: relative; }
  .controls { display: flex; align-items: center; justify-content: space-between; }
  .round { width: 46px; height: 46px; padding: 0; border-radius: 50%; font-size: 1.5rem; line-height: 1; }
  .play-now { position: relative; }
  .play-now:not(:disabled) { opacity: 1; border-color: transparent; }
  .ring { position: absolute; inset: -3px; width: calc(100% + 6px); height: calc(100% + 6px); transform: rotate(-90deg); pointer-events: none; }
  .ring circle { fill: none; stroke-width: 3; }
  .ring .track { stroke: var(--line); }
  .ring .fill { stroke: var(--accent); stroke-dasharray: 100; stroke-linecap: round; transition: stroke-dashoffset 0.25s linear; }
  .new-game { padding: 10px 28px; font-weight: 700; border-radius: 23px; background: var(--accent); border-color: var(--accent); color: white; }
  aside { width: min(92vw, 320px); display: flex; flex-direction: column; gap: 18px; }
  section { display: flex; flex-direction: column; gap: 10px; }
  .heading { margin: 0; font-size: 0.95rem; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }
  button, select { font: inherit; padding: 6px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); }
  button { cursor: pointer; }
  button:disabled { cursor: default; opacity: 0.4; }
  .error { color: var(--x); }
  /* on touch screens the character descriptions are not tooltips but this line */
  .touch-description { display: none; margin: 0; font-size: 0.85rem; line-height: 1.4; }
  @media (hover: none) {
    .touch-description { display: block; }
  }
  @media (max-width: 600px) {
    main { padding: 10px 8px; }
    h1 { font-size: 1.3rem; }
    .layout { gap: 16px; }
  }
  .check { flex-direction: row; align-items: center; gap: 8px; cursor: pointer; }
  .check input { width: 18px; height: 18px; accent-color: var(--accent); }
  .analysis { margin: 0; font-size: 0.88rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  table { width: 100%; font-size: 0.88rem; border-collapse: collapse; }
  th, td { text-align: left; padding: 4px 6px; }
  th { font-weight: 600; opacity: 0.7; }
  tbody tr { cursor: default; }
  tbody tr:hover { background: var(--cell-hover); }
  .num { text-align: right; }
  /* the game over banner, over the board */
  .result {
    position: absolute;
    inset: 0;
    z-index: 5;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: rgb(0 0 0 / 0.55);
    backdrop-filter: blur(2px);
    animation: fade-in 0.3s ease-out;
  }
  .result-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    padding: 28px 40px;
    border-radius: 16px;
    background: var(--panel);
    border: 3px solid var(--accent);
    box-shadow: 0 12px 40px rgb(0 0 0 / 0.5);
    text-align: center;
    animation: pop 0.35s cubic-bezier(0.2, 1.4, 0.4, 1);
  }
  .win .result-card { border-color: #f2c14e; }
  .loss .result-card { border-color: var(--x); }
  .result-icon { font-size: 3.5rem; line-height: 1.1; }
  .result h2 { margin: 0; font-size: 2.4rem; }
  .win h2 { color: #f2c14e; }
  .result p { margin: 0 0 10px; opacity: 0.85; }
  .primary { padding: 10px 28px; font-weight: 700; border-radius: 23px; background: var(--accent); border-color: var(--accent); color: white; }
  @keyframes fade-in { from { opacity: 0; } }
  @keyframes pop { from { transform: scale(0.7); opacity: 0; } }
</style>
