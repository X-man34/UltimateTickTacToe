<script lang="ts">
  // The lobby of an online game. It has two faces:
  // - invited (opened from someone's link or QR code): only your name, the code and Join, so there is no doubt that you
  //   are joining their game;
  // - opened from the Online friend card: start a game (then the code, the link, a QR code and the share sheet while you
  //   wait), with joining by a code someone read out to you tucked away below.
  // It closes itself once both players are in.
  import qrcode from 'qrcode-generator'
  import { untrack } from 'svelte'
  import { parseCode } from '../online/code'
  import type { Side } from '../online/room'
  import type { OnlineView } from '../online/session.svelte'

  interface Props {
    /** the game being set up, if there is one */
    view: OnlineView | null
    /** a code from a join link: the lobby only offers to join that game */
    joinCode?: string | null
    name: string
    onhost: (side: Side, name: string, analysis: boolean) => void
    onjoin: (code: string, name: string) => void
    /** closes the dialog; a game being hosted keeps waiting */
    onclose: () => void
    /** gives up the game being set up */
    oncancelgame: () => void
  }
  let { view, joinCode = null, name, onhost, onjoin, onclose, oncancelgame }: Props = $props()

  let dialog: HTMLDialogElement
  $effect(() => {
    dialog.showModal()
  })

  let myName = $state(untrack(() => name))
  let side = $state<'x' | 'o' | 'random'>('random')
  let analysis = $state(false)
  let typed = $state(untrack(() => joinCode ?? ''))
  const parsed = $derived(parseCode(typed))
  const invited = $derived(joinCode !== null)
  let copied = $state(false)

  /** the encryption online games use only exists on secure pages: https, or localhost */
  const secure = typeof isSecureContext === 'undefined' || isSecureContext
  const waiting = $derived(view?.phase === 'hosting')
  const joining = $derived(view?.phase === 'joining')
  const full = $derived(view?.phase === 'full')

  const qr = $derived.by(() => {
    if (!view || !waiting) return ''
    const q = qrcode(0, 'M')
    q.addData(view.link)
    q.make()
    return q.createSvgTag({ cellSize: 4, margin: 2, scalable: true })
  })

  function start() {
    const chosen: Side = side === 'x' ? 1 : side === 'o' ? 2 : Math.random() < 0.5 ? 1 : 2
    onhost(chosen, myName.trim(), analysis)
  }

  async function copy() {
    if (!view) return
    await navigator.clipboard?.writeText(view.link).catch(() => {})
    copied = true
    setTimeout(() => (copied = false), 1500)
  }

  const canShare = typeof navigator !== 'undefined' && 'share' in navigator
  function share() {
    if (view) void navigator.share({ title: 'Ultimate Tic Tac Toe', text: `Play Ultimate Tic Tac Toe with me! Code ${view.code}`, url: view.link }).catch(() => {})
  }
</script>

<dialog bind:this={dialog} oncancel={(e) => { e.preventDefault(); onclose() }} data-testid="lobby">
  <div class="head">
    <h2>🌐 {invited && !waiting ? 'Join a game' : 'Play a friend online'}</h2>
    <button class="close" onclick={onclose} aria-label="Close">✕</button>
  </div>

  {#if waiting && view}
    <p class="lead">Send your friend this link, or the code. The game starts as soon as they open it.</p>
    <div class="code" data-testid="lobby-code">{view.code}</div>
    <div class="share">
      <input readonly value={view.link} onfocus={(e) => e.currentTarget.select()} data-testid="lobby-link" aria-label="Join link" />
      <button class="primary" onclick={copy} data-testid="lobby-copy">{copied ? 'Copied!' : 'Copy link'}</button>
      {#if canShare}<button onclick={share}>Share…</button>{/if}
    </div>
    <div class="qr" aria-label="QR code of the link">{@html qr}</div>
    <p class="wait"><span class="dot" aria-hidden="true"></span> Waiting for your friend…</p>
    <div class="actions">
      <button class="danger" onclick={oncancelgame}>Cancel game</button>
      <span class="spacer"></span>
      <button onclick={onclose}>Close and wait</button>
    </div>
  {:else if joining}
    <p class="wait"><span class="dot" aria-hidden="true"></span> Joining game {view?.code}…</p>
    <p class="hint">This takes a moment. If it does not start, check that the host still has the game open.</p>
    <div class="actions"><button class="danger" onclick={oncancelgame}>Cancel</button></div>
  {:else}
    {#if full}<p class="error" data-testid="lobby-full">That game already has two players.</p>{/if}
    {#if !secure}<p class="error" data-testid="lobby-insecure">Online games need a secure page: open the site over https (or on this computer as localhost).</p>{/if}
    {#snippet joinForm(label: string)}
      <form class="join" onsubmit={(e) => { e.preventDefault(); if (parsed && secure) onjoin(parsed, myName.trim()) }}>
        <input bind:value={typed} placeholder="Code, e.g. K7M2Q-X9PDA" autocapitalize="characters" autocomplete="off" spellcheck="false" aria-label="Game code" data-testid="lobby-join-code" />
        <button class="primary" disabled={!parsed || !secure} data-testid="lobby-join">{label}</button>
      </form>
    {/snippet}

    {#if invited}
      <!-- someone's link: only joining their game -->
      <p class="lead" data-testid="lobby-invited">You're invited to a game of Ultimate Tic Tac Toe.</p>
      <label>Your name (shown to your friend)
        <input bind:value={myName} maxlength="24" placeholder="Anonymous" data-testid="lobby-name" />
      </label>
      <div class="invite-code">
        <span class="title">Game code</span>
        {@render joinForm('Join game')}
      </div>
    {:else}
      <label>Your name (shown to your friend)
        <input bind:value={myName} maxlength="24" placeholder="Anonymous" data-testid="lobby-name" />
      </label>
      <section>
        <h3>Start a game</h3>
        <div class="sides" role="radiogroup" aria-label="You play">
          {#each [['x', 'X (first)'], ['o', 'O (second)'], ['random', 'Random']] as [value, label]}
            <label class={['side', { on: side === value }]}><input type="radio" name="side" value={value} bind:group={side} /> {label}</label>
          {/each}
        </div>
        <label class="check"><input type="checkbox" bind:checked={analysis} data-testid="lobby-analysis" /> Evaluation bar</label>
        <button class="primary wide" onclick={start} disabled={!secure} data-testid="lobby-host">Create a link to send</button>
      </section>
      <details class="have-code" data-testid="lobby-have-code">
        <summary>Have a code from a friend?</summary>
        {@render joinForm('Join')}
      </details>
    {/if}
  {/if}
</dialog>

<style>
  dialog {
    width: min(94vw, 440px);
    max-height: 92vh;
    border: 1px solid var(--line);
    border-radius: 12px;
    background: var(--panel);
    color: var(--text);
    padding: 18px 20px 20px;
  }
  dialog::backdrop { background: rgb(0 0 0 / 0.55); }
  .head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  h2 { margin: 0; font-size: 1.2rem; }
  h3 { margin: 0 0 8px; font-size: 1rem; }
  section { margin-top: 18px; display: flex; flex-direction: column; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }
  input { font: inherit; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--line); background: var(--cell); color: var(--text); min-width: 0; }
  button { font: inherit; padding: 8px 14px; border-radius: 8px; border: 1px solid var(--line); background: var(--cell); color: var(--text); cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: default; }
  .primary { background: var(--accent); border-color: var(--accent); color: white; font-weight: 600; }
  .wide { width: 100%; margin-top: 10px; }
  .danger { color: var(--x); }
  .close { width: 36px; height: 36px; padding: 0; border-radius: 50%; }
  .sides { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .side { flex-direction: row; justify-content: center; align-items: center; padding: 8px 4px; border: 2px solid var(--line); border-radius: 8px; background: var(--cell); cursor: pointer; font-weight: 600; }
  .side.on { border-color: var(--accent); background: var(--cell-open); }
  .side input { position: absolute; opacity: 0; pointer-events: none; }
  .join { display: flex; gap: 8px; }
  .check { flex-direction: row; align-items: center; gap: 8px; margin-top: 12px; cursor: pointer; }
  .check input { width: 18px; height: 18px; flex: none; margin: 0; accent-color: var(--accent); }
  .invite-code { display: flex; flex-direction: column; gap: 4px; margin-top: 14px; font-size: 0.9rem; }
  .have-code { margin-top: 18px; font-size: 0.9rem; }
  .have-code summary { cursor: pointer; opacity: 0.8; margin-bottom: 8px; }
  .join input { flex: 1; text-transform: uppercase; letter-spacing: 0.05em; }
  .lead { margin: 4px 0 12px; line-height: 1.4; }
  .code { font: 700 2rem ui-monospace, monospace; letter-spacing: 0.08em; text-align: center; padding: 8px; border-radius: 10px; background: var(--cell); border: 1px solid var(--line); user-select: all; }
  .share { display: flex; gap: 6px; margin-top: 10px; }
  .share input { flex: 1; font-size: 0.8rem; }
  .qr { width: 168px; margin: 14px auto 4px; background: white; padding: 6px; border-radius: 8px; }
  .qr :global(svg) { display: block; width: 100%; height: auto; }
  .wait { display: flex; align-items: center; gap: 8px; margin: 12px 0; font-weight: 600; }
  .hint { margin: 0 0 12px; opacity: 0.75; font-size: 0.9rem; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); animation: pulse 1.2s ease-in-out infinite; }
  .error { color: var(--x); font-weight: 600; margin: 0 0 12px; }
  .actions { display: flex; gap: 8px; align-items: center; margin-top: 8px; }
  .spacer { flex: 1; }
  @keyframes pulse { 50% { opacity: 0.3; transform: scale(0.8); } }
</style>
