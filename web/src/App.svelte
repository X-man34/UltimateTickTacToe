<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import Board from './lib/Board.svelte'
  import EvalBar from './lib/EvalBar.svelte'
  import OpponentMaker from './lib/OpponentMaker.svelte'
  import OpponentPicker from './lib/OpponentPicker.svelte'
  import OnlineLobby from './lib/OnlineLobby.svelte'
  import Chat from './lib/Chat.svelte'
  import { OnlineSession } from './online/session.svelte'
  import { parseJoinHash } from './online/code'
  import { wasmRules } from './online/rules'
  import type { Side } from './online/room'
  import { FRIEND, ONLINE, PRESETS, budget, describe, loadCustom, newOpponent, saveCustom, searchSettings, threadsFor, type Opponent } from './lib/opponents'
  import { EngineClient } from './engine/client'
  import type { Stats } from './engine/protocol'
  import { gameClass, newGame, type Game } from './engine/rules'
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
  const opponents = $derived([FRIEND, ONLINE, ...PRESETS, ...custom])
  // Milo (Medium) for a first visit
  let opponentId = $state(localStorage.getItem('uttt.opponent') || 'milo')
  const opponent = $derived(opponents.find((o) => o.id === opponentId) ?? PRESETS[2])
  $effect(() => localStorage.setItem('uttt.opponent', opponentId))
  /** pass and play: both sides are people at this device */
  const vsHuman = $derived(opponent.kind === 'human')
  /** a friend on another device */
  const vsOnline = $derived(opponent.kind === 'online')
  // switching to a bot in the middle of a game: it takes over the side that is not the player's
  $effect(() => {
    void opponentId // runs when the opponent changes, and only then
    untrack(() => {
      if (!vsHuman) void botMove()
    })
  })
  let editing = $state<Opponent | null>(null)

  // the phone layout: the board fills the screen, everything else is in a menu that slides in from the left
  const PHONE = '(max-width: 700px)'
  let mobile = $state(matchMedia(PHONE).matches)
  let menuOpen = $state(false)
  onMount(() => {
    const query = matchMedia(PHONE)
    const changed = () => {
      mobile = query.matches
      if (!mobile) menuOpen = false
    }
    query.addEventListener('change', changed)
    return () => query.removeEventListener('change', changed)
  })
  // the page behind an open menu does not scroll
  $effect(() => {
    document.body.style.overflow = menuOpen ? 'hidden' : ''
  })
  function chooseOpponent(id: string) {
    if (id === opponentId) {
      if (id === 'online' && !session?.active) lobbyOpen = true
      if (mobile) menuOpen = false
      return
    }
    if (vsOnline && session?.active) {
      if (!confirm(`Leave the online game with ${onlineView?.opponentLabel ?? 'your friend'}?`)) return
      session.leave()
    }
    const wasOnline = vsOnline
    opponentId = id
    if (mobile) menuOpen = false
    if (id === 'online') {
      if (!session?.active) lobbyOpen = true
    } else if (wasOnline) void restart() // off the online game's board
  }

  // ---- online games (src/online/) ----
  let session = $state<OnlineSession | null>(null)
  const onlineView = $derived(vsOnline ? (session?.view ?? null) : null)
  let lobbyOpen = $state(false)
  /** a code from a join link, waiting for the player to confirm */
  let lobbyJoin = $state<{ code: string; hostPrefix: string | null } | null>(null)
  let playerName = $state(localStorage.getItem('uttt.name') ?? '')
  $effect(() => localStorage.setItem('uttt.name', playerName))
  /** the chat sheet of the phone layout */
  let chatOpen = $state(false)
  /** how many of the friend's messages have been seen (for the unread count on the phone) */
  let chatSeen = $state(0)
  const theirLines = $derived(onlineView ? onlineView.chat.filter((l) => l.from === 'them').length : 0)
  const unread = $derived(Math.max(0, theirLines - chatSeen))
  $effect(() => {
    if (!mobile || chatOpen) chatSeen = theirLines
  })
  let GameClass: typeof Game | null = null

  async function startOnline() {
    GameClass = await gameClass()
    const Made = GameClass
    session = new OnlineSession(wasmRules(() => new Made()))
    const link = parseJoinHash(location.hash)
    if (link) {
      const url = new URL(location.href)
      url.hash = ''
      history.replaceState(null, '', url) // the code is not kept in the address bar
      opponentId = 'online'
      if (OnlineSession.savedCode() === link.code) session.restore()
      else {
        lobbyJoin = link
        lobbyOpen = true
      }
    } else if (vsOnline && !session.restore()) lobbyOpen = true
  }

  function hostOnline(side: Side, name: string, analysis: boolean) {
    playerName = name
    void session?.host(side, name, analysis)
  }

  function joinOnline(code: string, name: string) {
    playerName = name
    const prefix = lobbyJoin?.code === code ? lobbyJoin.hostPrefix : null
    void session?.join(code, prefix, name)
  }

  function leaveOnline() {
    if (!confirm(`Leave the game with ${onlineView?.opponentLabel ?? 'your friend'}?`)) return
    session?.leave()
    lobbyOpen = true
  }

  // the lobby closes once the friend is in, and opens to say a game is full
  $effect(() => {
    const phase = onlineView?.phase
    if (phase === 'playing') untrack(() => {
      lobbyOpen = false
      lobbyJoin = null
    })
    if (phase === 'full') untrack(() => (lobbyOpen = true))
  })

  // the board follows the online game's moves
  $effect(() => {
    const list = onlineView?.moves
    if (list) untrack(() => showMoves(list))
  })
  function showMoves(list: number[]) {
    if (!GameClass || (game && keyOf(Array.from(game.moves())) === keyOf(list))) return
    game?.free()
    game = new GameClass()
    for (const cell of list) game.play(cell)
    stats = null
    refresh()
  }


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
  const analysing = $derived((vsHuman && analysisOn) || (vsOnline && !!onlineView?.analysis && onlineView.phase === 'playing'))
  /** the most Nova thinks about a position; its verdict shows at once and sharpens while it thinks */
  const ANALYSIS_SECONDS = 8
  /** a live evaluation is shown once the search has done this many iterations (a few milliseconds) */
  const MIN_LIVE_ITERATIONS = 2000
  // against a bot: the evaluation bar can be switched off
  let showBar = $state(localStorage.getItem('uttt.showBar') !== '0')
  $effect(() => localStorage.setItem('uttt.showBar', showBar ? '1' : '0'))
  /** whether the evaluation bar shows: with analysis between two people (here, or online if both agreed), by choice against a bot */
  const barOn = $derived(vsOnline ? analysing : vsHuman ? analysisOn : showBar)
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
        const request = { moves: list, iterations: NOVA.iterations, timeMs: ANALYSIS_SECONDS * 1000, ...searchSettings(NOVA) }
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

  /** the winner, counting a resignation in an online game */
  const finalOutcome = $derived(onlineView?.resigned ? 3 - onlineView.resigned : outcome)
  // the game's end goes into the chat
  $effect(() => {
    const v = onlineView
    if (!v || outcome === 0 || v.resigned) return
    const text = outcome === 3 ? 'Draw.' : outcome === v.mySide ? 'You won.' : `${v.opponentLabel} won.`
    untrack(() => session?.note(text))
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
    if (!game || outcome !== 0 || toMove === humanSide || thinking || opponent.kind === 'human' || opponent.kind === 'online') return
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
        ...searchSettings(o),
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
    if (vsOnline) {
      session?.play(cell) // the board follows once the room has the move
      return
    }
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

  /** the New game button: a new game, or online, a rematch the friend has to accept */
  function newGameClicked() {
    if (vsOnline) session?.requestRematch()
    else void restart()
  }

  function undo() {
    if (vsOnline) {
      session?.requestUndo()
      return
    }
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

  onMount(() => {
    void restart().then(startOnline)
    return () => session?.close()
  })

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
    if (vsOnline) {
      const v = onlineView
      if (!v) return 'Start or join an online game.'
      if (v.phase === 'hosting') return 'Waiting for your friend to join…'
      if (v.phase === 'joining') return 'Joining the game…'
      if (v.phase === 'full') return 'That game already has two players.'
      if (v.phase === 'left') return `${v.opponentLabel} left the game.`
      if (finalOutcome !== 0) return 'Game over.'
      return v.myTurn ? 'Your move.' : `Waiting for ${v.opponentLabel}…`
    }
    if (outcome !== 0) return 'Game over.'
    if (vsHuman) return toMove === 1 ? 'X to move.' : 'O to move.'
    if (thinking) return `${opponent.name} is thinking… ${Math.round(progress * 100)}%`
    return toMove === humanSide ? 'Your move.' : `${opponent.name} to move.`
  })
  // the game over banner
  const result = $derived.by(() => {
    if (vsOnline) {
      const v = onlineView
      if (!v || finalOutcome === 0) return null
      const name = v.opponentLabel
      if (finalOutcome === 3) return { kind: 'draw', title: 'Draw', detail: `You and ${name} are evenly matched.` }
      if (finalOutcome === v.mySide) return { kind: 'win', title: 'You win!', detail: v.resigned ? `${name} resigned.` : `You beat ${name}.` }
      return { kind: 'loss', title: `${name} wins`, detail: v.resigned ? 'You resigned.' : `${name} got you this time.` }
    }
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

<svelte:window onkeydown={(e) => { if (e.key === 'Escape' && menuOpen) menuOpen = false }} />

{#snippet themeSwitch()}
  <div class="theme" role="group" aria-label="Colour theme">
    {#each ['dark', 'light', 'system'] as t}
      <button class={{ on: theme === t }} onclick={() => (theme = t as Theme)}>{t[0].toUpperCase() + t.slice(1)}</button>
    {/each}
  </div>
{/snippet}

{#snippet presence(online: boolean)}
  <span class={['presence', { on: online }]} title={online ? 'Online' : 'Away'} aria-label={online ? 'online' : 'away'} data-testid="presence"></span>
{/snippet}

{#snippet requests()}
  {#if onlineView?.undoRequest?.from === 'them'}
    <div class="request" role="alert" data-testid="undo-request">
      <span>{onlineView.opponentLabel} wants a take-back</span>
      <button class="primary small" onclick={() => session?.answerUndo(true)} data-testid="undo-allow">Allow</button>
      <button class="small" onclick={() => session?.answerUndo(false)} data-testid="undo-decline">No</button>
    </div>
  {:else if onlineView?.rematchRequest?.from === 'them'}
    <div class="request" role="alert" data-testid="rematch-request">
      <span>{onlineView.opponentLabel} wants a rematch</span>
      <button class="primary small" onclick={() => session?.answerRematch(true)} data-testid="rematch-accept">Play</button>
      <button class="small" onclick={() => session?.answerRematch(false)} data-testid="rematch-decline">No</button>
    </div>
  {:else if onlineView?.analysisRequest?.from === 'them'}
    <div class="request" role="alert" data-testid="analysis-request">
      <span>{onlineView.opponentLabel}: evaluation bar {onlineView.analysisRequest.on ? 'on' : 'off'}?</span>
      <button class="primary small" onclick={() => session?.answerAnalysis(true)} data-testid="analysis-agree">Yes</button>
      <button class="small" onclick={() => session?.answerAnalysis(false)} data-testid="analysis-decline">No</button>
    </div>
  {:else if onlineView?.rematchRequest?.from === 'me' || onlineView?.undoRequest?.from === 'me' || onlineView?.analysisRequest?.from === 'me'}
    <p class="request waiting" data-testid="request-waiting"><span>Waiting for {onlineView.opponentLabel} to answer…</span></p>
  {/if}
{/snippet}

{#snippet chat()}
  {#if onlineView}
    <Chat
      lines={onlineView.chat}
      opponentLabel={onlineView.opponentLabel}
      enabled={onlineView.phase === 'playing'}
      onsend={(text) => session?.sendChat(text) ?? false}
    />
  {/if}
{/snippet}

{#snippet analysisLine()}
  {#if analysing && verdict}
    <p class="analysis" data-testid="analysis-line" title={lastMoveMark?.label}>
      Last move ({verdict.mover === 1 ? 'X' : 'O'}): <strong style:color={verdict.color}>{verdict.symbol} {verdict.name}</strong>
    </p>
  {/if}
{/snippet}

<main class={{ phone: mobile }}>
  {#if mobile}
    <!-- the phone layout: a bar with the menu, who you play and the status; the board below fills the screen -->
    <div class="topbar">
      <button class="menu-button" onclick={() => (menuOpen = true)} aria-label="Menu" aria-expanded={menuOpen} aria-controls="menu" data-testid="menu-button">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M3 12h18M3 18h18" /></svg>
      </button>
      <button class="who" onclick={() => (menuOpen = true)} title="Change opponent" data-testid="who">
        <span class="who-icon" aria-hidden="true">{opponent.icon}</span>
        <span class="who-name">{onlineView && onlineView.phase !== 'hosting' && onlineView.phase !== 'joining' ? onlineView.opponentLabel : opponent.name}</span>
        {#if onlineView && onlineView.phase === 'playing'}{@render presence(onlineView.opponentOnline)}{/if}
      </button>
      <p class="status" data-testid="status">{status}</p>
      {#if onlineView && (onlineView.phase === 'playing' || onlineView.phase === 'left')}
        <button class="chat-button" onclick={() => (chatOpen = true)} aria-label={unread ? `Chat, ${unread} unread` : 'Chat'} data-testid="chat-button">
          💬{#if unread}<span class="unread" data-testid="unread">{unread}</span>{/if}
        </button>
      {/if}
    </div>
  {:else}
    <header>
      <h1>Ultimate Tic Tac Toe</h1>
      {@render themeSwitch()}
    </header>
    <p class="status" data-testid="status">{status}</p>
  {/if}

  <div class="layout">
    <div class="play-area">
      <div class={['bar-slot', { off: !barOn }]} style:visibility={barOn ? 'visible' : 'hidden'}><EvalBar {xValue} proven={xProven} /></div>
      <div class="board-column">
        <div class="board-wrap">
          <Board {cells} {subBoards} {active} {legal} {hints} {highlight} mark={lastMoveMark} lastMove={moves.at(-1) ?? null} disabled={vsOnline ? !onlineView?.myTurn || finalOutcome !== 0 : thinking || (!vsHuman && toMove !== humanSide) || outcome !== 0} onplay={play} />
          {#if result}
            <div class={['result', result.kind]} role="alert" data-testid="result">
              <div class="result-card">
                <div class="result-icon" aria-hidden="true">{result.kind === 'win' ? '🏆' : result.kind === 'draw' ? '🤝' : (finishedAgainst ?? opponent).icon}</div>
                <h2>{result.title}</h2>
                <p>{result.detail}</p>
                {#if vsOnline && onlineView?.rematchRequest?.from === 'me'}
                  <p class="waiting">Waiting for {onlineView.opponentLabel}…</p>
                {:else if vsOnline && onlineView?.phase !== 'playing'}
                  <p class="waiting">{onlineView?.opponentLabel} left.</p>
                {:else}
                  <button class="primary" onclick={newGameClicked} data-testid="play-again">{vsOnline ? (onlineView?.rematchRequest?.from === 'them' ? 'Accept rematch' : 'Rematch') : 'Play again'}</button>
                {/if}
              </div>
            </div>
          {/if}
        </div>
        <div class="controls">
          <button class="round" onclick={undo} disabled={vsOnline ? !onlineView?.canUndo : thinking || moves.length === 0} title={vsOnline ? 'Ask to take back your move' : 'Undo'} aria-label={vsOnline ? 'Ask to take back your move' : 'Undo'} data-testid="undo">↺</button>
          <button class="new-game" onclick={newGameClicked} disabled={vsOnline && onlineView?.phase !== 'playing'} data-testid="new-game">{vsOnline ? 'Rematch' : 'New game'}</button>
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
        {#if mobile}
          {@render analysisLine()}
          {#if error}<p class="error">{error}</p>{/if}
        {/if}
        {@render requests()}
      </div>
    </div>

    {#if mobile && menuOpen}
      <button class="scrim" onclick={() => (menuOpen = false)} aria-label="Close the menu" tabindex="-1" data-testid="scrim"></button>
    {/if}
    <aside id="menu" class={{ drawer: mobile, open: menuOpen }} inert={mobile && !menuOpen} aria-label="Game settings" data-testid="menu">
      {#if mobile}
        <div class="drawer-head">
          <h1>Ultimate Tic Tac Toe</h1>
          <button class="close" onclick={() => (menuOpen = false)} aria-label="Close the menu" data-testid="menu-close">✕</button>
        </div>
      {/if}
      <section>
        <h2 class="heading">Choose your opponent</h2>
        <OpponentPicker
          {opponents}
          selected={opponentId}
          disabled={thinking}
          onselect={chooseOpponent}
          onedit={(id) => (editing = custom.find((c) => c.id === id) ?? null)}
          onmake={() => (editing = newOpponent(opponent))}
        />
        <p class="touch-description" data-testid="touch-description">{opponent.icon} <strong>{opponent.name}</strong> – {describe(opponent)}</p>
        {#if vsHuman}
          <label class="check"><input type="checkbox" bind:checked={analysisOn} data-testid="analysis" /> AI analysis (Nova)</label>
          {#if !mobile}{@render analysisLine()}{/if}
        {:else if vsOnline}
          <div class="online" data-testid="online-panel">
            {#if onlineView && onlineView.phase !== 'full'}
              <p class="online-who">
                {#if onlineView.phase === 'playing' || onlineView.phase === 'left'}
                  {@render presence(onlineView.opponentOnline && onlineView.phase === 'playing')}
                  <strong>{onlineView.opponentLabel}</strong>
                  <span class="muted">· you play {onlineView.mySide === 1 ? 'X' : 'O'}</span>
                {:else}
                  <strong>{onlineView.phase === 'hosting' ? 'Waiting for your friend' : 'Joining'}</strong>
                {/if}
              </p>
              <p class="muted small-text">
                Game {onlineView.code}
                {#if onlineView.connected === 0}· <span class="warn">connecting…</span>{/if}
              </p>
              {#if onlineView.phase === 'playing'}
                <label class="check" title="Both players have to agree to a change">
                  <input type="checkbox" checked={onlineView.analysis} disabled={!!onlineView.analysisRequest}
                    onchange={(e) => { const on = e.currentTarget.checked; e.currentTarget.checked = onlineView.analysis; session?.requestAnalysis(on) }}
                    data-testid="online-analysis" />
                  Evaluation bar
                </label>
                {#if !mobile && analysing}{@render analysisLine()}{/if}
              {/if}
              <div class="online-actions">
                {#if onlineView.phase === 'hosting'}<button class="primary" onclick={() => (lobbyOpen = true)}>Show the link</button>{/if}
                {#if onlineView.phase === 'playing' && finalOutcome === 0 && onlineView.moves.length > 0}<button onclick={() => confirm('Resign this game?') && session?.resign()} data-testid="resign">Resign</button>{/if}
                <button class="danger" onclick={leaveOnline} data-testid="leave">Leave game</button>
              </div>
            {:else}
              <button class="primary" onclick={() => (lobbyOpen = true)} data-testid="open-lobby">Start or join a game</button>
            {/if}
          </div>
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
        {#if topMoves.length && !vsHuman && !vsOnline}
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
        {#if error && !mobile}<p class="error">{error}</p>{/if}
      </section>
      {#if vsOnline && !mobile && onlineView && onlineView.phase !== 'hosting' && onlineView.phase !== 'joining'}
        <section>
          <h2 class="heading">Chat</h2>
          {@render chat()}
        </section>
      {/if}
      {#if mobile}
        <section>
          <h2 class="heading">Theme</h2>
          {@render themeSwitch()}
        </section>
      {/if}
    </aside>
  </div>
</main>

{#if mobile && chatOpen && onlineView}
  <button class="scrim light" onclick={() => (chatOpen = false)} aria-label="Close the chat" tabindex="-1"></button>
  <div class="chat-sheet" role="dialog" aria-label="Chat" data-testid="chat-sheet">
    <div class="sheet-head">
      <strong>Chat with {onlineView.opponentLabel}</strong>
      <button class="close" onclick={() => (chatOpen = false)} aria-label="Close the chat">✕</button>
    </div>
    {@render chat()}
  </div>
{/if}

{#if lobbyOpen && session}
  <OnlineLobby
    view={session.view}
    joinCode={lobbyJoin?.code ?? null}
    name={playerName}
    onhost={hostOnline}
    onjoin={joinOnline}
    onclose={() => {
      lobbyOpen = false
      lobbyJoin = null
    }}
    oncancelgame={() => {
      session?.leave()
      lobbyJoin = null
    }}
  />
{/if}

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
  /* ---- the phone layout (main.phone, up to 700 px wide): the board fills the screen, the rest is in the menu ---- */
  main.phone { padding: 0 6px 10px; gap: 6px; min-height: 100dvh; box-sizing: border-box; }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    padding: 6px 0;
    background: var(--bg);
  }
  .menu-button { flex: none; display: grid; place-items: center; width: 44px; height: 44px; padding: 0; border-radius: 10px; }
  .menu-button svg { width: 22px; height: 22px; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; }
  .who { flex: none; display: flex; align-items: center; gap: 6px; max-width: 45%; height: 44px; padding: 0 14px 0 10px; border-radius: 22px; }
  .who-icon { font-size: 1.3rem; line-height: 1; }
  .who-name { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .phone .status { flex: 1; min-width: 0; text-align: right; font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .phone .layout { flex: 1; align-items: center; width: 100%; }
  .phone .play-area { gap: 6px; }
  .phone .bar-slot.off { display: none; }
  /* as big as the screen allows: its width less the padding and the bar, or its height less the top bar and the buttons */
  .phone .board-wrap { --board-size: min(calc(100vw - 40px), calc(100dvh - 170px)); --board-gap: 6px; }
  .phone .bar-slot.off + .board-column .board-wrap { --board-size: min(calc(100vw - 12px), calc(100dvh - 170px)); }
  .phone .round { width: 50px; height: 50px; }
  .phone .bar-slot { margin-bottom: 62px; }
  /* the analysis line and errors hang below the buttons without making the column taller, so the bar stays as tall as the board */
  .phone .board-column { position: relative; }
  .phone .board-column > .analysis, .phone .board-column > .error { position: absolute; top: 100%; left: 0; right: 0; margin: 8px 0 0; text-align: center; }
  .phone .result-card { padding: 18px 24px; }
  .phone .result h2 { font-size: 1.8rem; }
  .phone .result-icon { font-size: 2.6rem; }
  .scrim {
    position: fixed;
    inset: 0;
    z-index: 30;
    padding: 0;
    border: none;
    border-radius: 0;
    background: rgb(0 0 0 / 0.5);
    animation: fade-in 0.2s ease-out;
  }
  aside.drawer {
    position: fixed;
    top: 0;
    bottom: 0;
    left: 0;
    z-index: 31;
    width: min(86vw, 340px);
    box-sizing: border-box;
    padding: 10px 14px 24px;
    overflow-y: auto;
    overscroll-behavior: contain;
    background: var(--panel);
    border-right: 1px solid var(--line);
    box-shadow: 8px 0 30px rgb(0 0 0 / 0.4);
    transform: translateX(-105%);
    visibility: hidden;
    transition: transform 0.25s ease-out, visibility 0s 0.25s;
  }
  aside.drawer.open { transform: none; visibility: visible; transition: transform 0.25s ease-out; }
  .drawer-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .drawer-head h1 { font-size: 1.15rem; }
  .close { width: 40px; height: 40px; padding: 0; border-radius: 50%; font-size: 1.1rem; }
  .drawer .theme { align-self: flex-start; }
  .drawer .theme button { padding: 8px 14px; font-size: 0.9rem; }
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
  /* ---- online games ---- */
  .presence { display: inline-block; flex: none; width: 9px; height: 9px; border-radius: 50%; background: var(--line); vertical-align: middle; }
  .presence.on { background: #3fb950; box-shadow: 0 0 0 2px rgb(63 185 80 / 0.25); }
  .online { display: flex; flex-direction: column; gap: 6px; }
  .online p { margin: 0; }
  .online-who { display: flex; align-items: center; gap: 8px; }
  .online-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
  .muted { opacity: 0.7; }
  .small-text { font-size: 0.82rem; }
  .warn { color: var(--last); }
  .danger { color: var(--x); }
  /* a request to answer: always one line; a long name is cut short with … */
  .request { display: flex; flex-wrap: nowrap; align-items: center; justify-content: center; gap: 8px; margin: 10px 0 0; padding: 6px 8px 6px 12px; border-radius: 10px; background: var(--panel); border: 1px solid var(--accent); font-size: 0.9rem; }
  .request span { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .request button { flex: none; }
  .request.waiting { border-color: var(--line); opacity: 0.8; }
  .small { padding: 4px 12px; font-size: 0.85rem; }
  .result .waiting { margin: 0; font-weight: 600; }
  .chat-button { position: relative; flex: none; width: 44px; height: 44px; padding: 0; border-radius: 10px; font-size: 1.25rem; }
  .unread { position: absolute; top: -4px; right: -4px; min-width: 18px; height: 18px; padding: 0 4px; box-sizing: border-box; border-radius: 9px; background: var(--x); color: white; font-size: 0.72rem; font-weight: 700; line-height: 18px; }
  .chat-sheet {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    z-index: 31;
    max-height: 62dvh;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 12px 12px calc(12px + env(safe-area-inset-bottom));
    background: var(--panel);
    border-top: 1px solid var(--line);
    border-radius: 16px 16px 0 0;
    box-shadow: 0 -8px 30px rgb(0 0 0 / 0.4);
    animation: slide-up 0.2s ease-out;
  }
  .scrim.light { background: rgb(0 0 0 / 0.2); }
  .sheet-head { display: flex; align-items: center; justify-content: space-between; }
  .phone .board-column > .request { position: absolute; top: 100%; left: 0; right: 0; z-index: 6; }
  @keyframes slide-up { from { transform: translateY(100%); } }
  @keyframes fade-in { from { opacity: 0; } }
  @keyframes pop { from { transform: scale(0.7); opacity: 0; } }
</style>
