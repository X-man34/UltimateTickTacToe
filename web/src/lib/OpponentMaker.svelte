<script lang="ts">
  // The opponent maker: start from a base (plain search, bob or frank) and tune it. Basic settings first, the rest under
  // "Advanced".
  import { untrack } from 'svelte'
  import { BASES, DEFAULTS, ICONS, type Opponent } from './opponents'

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

  const usesNetwork = $derived(draft.base !== 'plain')
  const threadLabel = $derived(draft.threads === 0 ? `all but one (${Math.max(1, cores - 1)})` : `${draft.threads}`)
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
      <label>Based on
        <select bind:value={draft.base}>
          {#each BASES as b}<option value={b.base}>{b.label}</option>{/each}
        </select>
        <small>{BASES.find((b) => b.base === draft.base)?.description}</small>
      </label>
      <label>Think time: {draft.thinkSeconds} s
        <input type="range" min="0.5" max="30" step="0.5" bind:value={draft.thinkSeconds} data-testid="maker-think" />
      </label>
      <label>Stupidity: {draft.stupidity}
        <input type="range" min="0" max="100" bind:value={draft.stupidity} />
        <small>0 plays its best move; higher values make it pick weaker moves more often, and above 75 it stops guarding against losses.</small>
      </label>
      <label>Threads: {threadLabel}
        <input type="range" min="0" max={cores} bind:value={draft.threads} disabled={!isolated} />
        <small>{isolated ? `How many of your ${cores} cores it uses; 0 means all but one.` : 'This page is not cross-origin isolated, so the engine runs on one thread.'}</small>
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
          <small>How strongly the policy network steers the search ({DEFAULTS.policyC} by default){usesNetwork ? '' : '; only with bob or frank'}.</small>
        </label>
        <label>Playout tactics: {Math.round(draft.rolloutHeuristic * 100)}%
          <input type="range" min="0" max="1" step="0.05" bind:value={draft.rolloutHeuristic} />
          <small>How often the quick simulated games take a win or block one instead of moving at random.</small>
        </label>
        <label>Memory: {draft.maxNodesMillions} million positions ({Math.round(draft.maxNodesMillions * 32)} MB)
          <input type="range" min="1" max="24" step="1" bind:value={draft.maxNodesMillions} />
          <small>The most positions the search keeps; when full it keeps searching within what it has.</small>
        </label>
        <button type="button" class="link" onclick={() => (draft = { ...draft, ...DEFAULTS, thinkSeconds: draft.thinkSeconds, stupidity: draft.stupidity, threads: draft.threads })}>Reset advanced settings</button>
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
  fieldset { border: none; padding: 0; margin: 0 0 12px; display: flex; flex-direction: column; gap: 12px; }
  legend { font-weight: 700; margin-bottom: 8px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }
  small { opacity: 0.65; font-size: 0.78rem; }
  details { margin-bottom: 12px; }
  summary { font-weight: 700; cursor: pointer; margin-bottom: 12px; }
  input:not([type=range]), select { font: inherit; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); }
  .actions { display: flex; gap: 8px; align-items: center; }
  .spacer { flex: 1; }
  button { font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid var(--line); background: var(--cell); color: var(--text); cursor: pointer; }
  .primary { background: var(--accent); border-color: var(--accent); color: white; }
  .danger { color: var(--x); }
  .icons { display: flex; flex-wrap: wrap; gap: 4px; }
  .icon { font-size: 1.3rem; padding: 2px 6px; border: 2px solid transparent; background: none; }
  .icon.on { border-color: var(--accent); }
  .link { align-self: flex-start; border: none; background: none; padding: 0; color: var(--accent); font-size: 0.85rem; }
</style>
