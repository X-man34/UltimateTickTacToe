<script lang="ts">
  // The opponent maker: pick a search method (Default, Bob AI, Frank AI), how long it searches (iterations or time) and
  // how well it plays. The rest is under "Advanced".
  import { untrack } from 'svelte'
  import { BASES, DEFAULTS, ICONS, MAX_ITERATIONS, MIN_ITERATIONS, formatCount, strengthAt, type Opponent } from './opponents'

  interface Props {
    opponent: Opponent
    /** true while making a new opponent, false when editing a saved one */
    isNew: boolean
    cores: number
    isolated: boolean
    onsave: (o: Opponent) => void
    ondelete: (o: Opponent) => void
    oncancel: () => void
  }
  let { opponent, isNew, cores, isolated, onsave, ondelete, oncancel }: Props = $props()

  // an editable copy; the original only changes on Save
  let draft = $state(untrack(() => ({ ...opponent })))
  let dialog: HTMLDialogElement

  $effect(() => {
    dialog.showModal()
  })

  // the iterations slider is logarithmic (100 to 75 million), in 1000 steps, snapped to two significant digits
  const STEPS = 1000
  const span = Math.log(MAX_ITERATIONS / MIN_ITERATIONS)
  const toIterations = (step: number) => {
    const raw = MIN_ITERATIONS * Math.exp((step / STEPS) * span)
    const magnitude = 10 ** Math.max(0, Math.floor(Math.log10(raw)) - 1)
    return Math.min(MAX_ITERATIONS, Math.max(MIN_ITERATIONS, Math.round(raw / magnitude) * magnitude))
  }
  const toStep = (iterations: number) => Math.round((Math.log(iterations / MIN_ITERATIONS) / span) * STEPS)
  let iterationStep = $state(untrack(() => toStep(draft.iterations)))
  $effect(() => {
    draft.iterations = toIterations(iterationStep)
  })

  const usesNetwork = $derived(draft.base !== 'plain')
</script>

<dialog bind:this={dialog} oncancel={oncancel} data-testid="maker">
  <form method="dialog" onsubmit={(e) => { e.preventDefault(); onsave({ ...draft, name: draft.name.trim() || 'Custom' }) }}>
    <h2>{draft.icon} {isNew ? 'New opponent' : 'Edit opponent'}</h2>

    <fieldset>
      <legend>Basic</legend>
      <label>Name <input bind:value={draft.name} maxlength="20" data-testid="maker-name" /></label>
      <div class="icons" role="radiogroup" aria-label="Icon">
        {#each ICONS as icon}
          <button type="button" class={['icon', { on: draft.icon === icon }]} role="radio" aria-checked={draft.icon === icon} onclick={() => (draft.icon = icon)}>{icon}</button>
        {/each}
      </div>

      <div class="group">
        <span class="title">Search method</span>
        <div class="methods" role="radiogroup" aria-label="Search method">
          {#each BASES as b}
            <label class={['method', { on: draft.base === b.base }]}>
              <input type="radio" name="base" value={b.base} bind:group={draft.base} data-testid={`maker-base-${b.base}`} />
              <span class="method-name">{b.label}</span>
              <span class="strength" aria-label={`strength ${b.strength} of 3`}>
                {#each [1, 2, 3] as n}<span class={['pip', { full: n <= b.strength }]}></span>{/each}
              </span>
            </label>
          {/each}
        </div>
        <small>{BASES.find((b) => b.base === draft.base)?.description}</small>
      </div>

      <div class="group">
        <span class="title">Stop searching after</span>
        <div class="row" role="radiogroup" aria-label="End condition">
          <label class="radio"><input type="radio" name="end" value="iterations" bind:group={draft.endCondition} data-testid="maker-end-iterations" /> Iterations</label>
          <label class="radio"><input type="radio" name="end" value="time" bind:group={draft.endCondition} data-testid="maker-end-time" /> Time</label>
        </div>
        {#if draft.endCondition === 'iterations'}
          <label>{formatCount(draft.iterations)} iterations
            <input type="range" min="0" max={STEPS} bind:value={iterationStep} data-testid="maker-iterations" />
          </label>
        {:else}
          <label>{draft.thinkSeconds} s
            <input type="range" min="0.5" max="60" step="0.5" bind:value={draft.thinkSeconds} data-testid="maker-think" />
          </label>
        {/if}
      </div>

      <label>Stupidity: {draft.stupidity}{draft.stupidity > 0 ? ` · wins about ${Math.round(strengthAt(draft.stupidity) * 20) * 5}% against full strength` : ''}
        <input type="range" min="0" max="100" bind:value={draft.stupidity} data-testid="maker-stupidity" />
      </label>
      <label>Threads: {draft.threads === 0 ? 'Max' : draft.threads}
        <input type="range" min="0" max={cores} bind:value={draft.threads} disabled={!isolated} data-testid="maker-threads" />
        {#if !isolated}<small>This page is not cross-origin isolated, so the engine runs on one thread.</small>{/if}
      </label>
    </fieldset>

    <details>
      <summary>Advanced</summary>
      <fieldset>
        <label>Exploration (C): {draft.c.toFixed(2)}
          <input type="range" min="0.2" max="4" step="0.05" bind:value={draft.c} />
          <small>Higher tries more different moves; lower digs deeper into the best ones. Used without a network ({DEFAULTS.c} by default).</small>
        </label>
        <label>Network guidance: {draft.policyC.toFixed(1)}
          <input type="range" min="0.5" max="8" step="0.1" bind:value={draft.policyC} disabled={!usesNetwork} />
          <small>How strongly the neural network steers the search ({DEFAULTS.policyC} by default){usesNetwork ? '' : '; only with Bob AI or Frank AI'}.</small>
        </label>
        <label>Playout tactics: {Math.round(draft.rolloutHeuristic * 100)}%
          <input type="range" min="0" max="1" step="0.05" bind:value={draft.rolloutHeuristic} />
          <small>How often the quick simulated games take a win or block one instead of moving at random.</small>
        </label>
        <label>Memory: {draft.maxNodesMillions} million positions ({Math.round(draft.maxNodesMillions * 32)} MB)
          <input type="range" min="1" max="24" step="1" bind:value={draft.maxNodesMillions} />
          <small>The most positions the search keeps; when full it keeps searching within what it has.</small>
        </label>
        <button type="button" class="link" onclick={() => (draft = { ...draft, c: DEFAULTS.c, policyC: DEFAULTS.policyC, rolloutHeuristic: DEFAULTS.rolloutHeuristic, maxNodesMillions: DEFAULTS.maxNodesMillions })}>Reset advanced settings</button>
      </fieldset>
    </details>

    <div class="actions">
      {#if !isNew}
        <button type="button" class="danger" onclick={() => ondelete(opponent)}>Delete</button>
      {/if}
      <span class="spacer"></span>
      <button type="button" onclick={oncancel}>Cancel</button>
      <button type="submit" class="primary" data-testid="maker-save">Save</button>
    </div>
  </form>
</dialog>

<style>
  dialog {
    width: min(94vw, 460px);
    max-height: 90vh;
    border: 1px solid var(--line);
    border-radius: 12px;
    background: var(--panel);
    color: var(--text);
    padding: 20px;
  }
  dialog::backdrop { background: rgb(0 0 0 / 0.55); }
  h2 { margin: 0 0 12px; font-size: 1.2rem; }
  fieldset { border: none; padding: 0; margin: 0 0 12px; display: flex; flex-direction: column; gap: 14px; }
  legend { font-weight: 700; margin-bottom: 8px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }
  .group { display: flex; flex-direction: column; gap: 6px; font-size: 0.9rem; }
  .title { font-size: 0.9rem; }
  .row { display: flex; gap: 16px; }
  .radio { flex-direction: row; align-items: center; gap: 6px; cursor: pointer; }
  small { opacity: 0.65; font-size: 0.78rem; }
  details { margin-bottom: 12px; }
  summary { font-weight: 700; cursor: pointer; margin-bottom: 12px; }
  input:not([type=range]):not([type=radio]) { font: inherit; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); }
  .methods { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
  .method {
    position: relative;
    align-items: center;
    gap: 6px;
    padding: 8px 4px;
    border: 2px solid var(--line);
    border-radius: 8px;
    background: var(--cell);
    cursor: pointer;
  }
  .method.on { border-color: var(--accent); background: var(--cell-open); }
  .method input { position: absolute; opacity: 0; pointer-events: none; }
  .method-name { font-weight: 600; }
  /* the strength bars: Default one, Bob AI two, Frank AI three */
  .strength { display: flex; gap: 3px; }
  .pip { width: 14px; height: 6px; border-radius: 3px; background: var(--line); }
  .pip.full { background: var(--accent); }
  .icons { display: flex; flex-wrap: wrap; gap: 4px; }
  .icon { font-size: 1.3rem; padding: 2px 6px; border: 2px solid transparent; background: none; }
  .icon.on { border-color: var(--accent); }
  .actions { display: flex; gap: 8px; align-items: center; }
  .spacer { flex: 1; }
  button { font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); cursor: pointer; }
  .primary { background: var(--accent); border-color: var(--accent); color: white; }
  .danger { color: var(--x); }
  .link { align-self: flex-start; border: none; background: none; padding: 0; color: var(--accent); font-size: 0.85rem; }
</style>
