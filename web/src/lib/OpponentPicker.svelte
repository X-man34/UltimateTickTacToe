<script lang="ts">
  // The opponent gallery: a card per character (icon, name, difficulty at the bottom, description on hover), the
  // player's own opponents (with an edit button), and a card to make a new one.
  import { DIFFICULTIES, describe, type Opponent } from './opponents'

  interface Props {
    opponents: Opponent[]
    selected: string
    disabled: boolean
    onselect: (id: string) => void
    onedit: (id: string) => void
    onmake: () => void
  }
  let { opponents, selected, disabled, onselect, onedit, onmake }: Props = $props()

  // Beginner green ... Master purple; custom grey
  const level = (d: string) => DIFFICULTIES.indexOf(d)
</script>

<div class="gallery" role="radiogroup" aria-label="Opponent">
  {#each opponents as o, i (o.id)}
    <div class="slot">
      <button
        class={['card', { selected: o.id === selected }]}
        role="radio"
        aria-checked={o.id === selected}
        aria-describedby={`tip-${o.id}`}
        {disabled}
        data-opponent={o.id}
        onclick={() => onselect(o.id)}
      >
        <span class="icon" aria-hidden="true">{o.icon}</span>
        <span class="name">{o.name}</span>
        <span class={['badge', { 'two-players': o.kind === 'human', online: o.kind === 'online' }]} data-level={level(o.difficulty)}>{o.difficulty}</span>
      </button>
      {#if !o.builtIn}
        <button class="edit" title={`Edit ${o.name}`} aria-label={`Edit ${o.name}`} {disabled} onclick={() => onedit(o.id)} data-testid="edit-opponent">✎</button>
      {/if}
      <span class={['tip', { left: i % 3 === 0, right: i % 3 === 2 }]} id={`tip-${o.id}`} role="tooltip" data-testid={`tip-${o.id}`}>
        <strong>{o.name}</strong>{o.kind === 'human' || o.kind === 'online' ? '' : ` · ${o.difficulty}`}<br />{describe(o)}
      </span>
    </div>
  {/each}
  <div class="slot">
    <button class="card make" {disabled} onclick={onmake} data-testid="make-opponent">
      <span class="icon" aria-hidden="true">＋</span>
      <span class="name">Make your own</span>
    </button>
  </div>
</div>

<style>
  .gallery {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
  }
  .slot { position: relative; display: flex; }
  .card {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    padding: 10px 4px 0;
    border: 2px solid var(--line);
    border-radius: 10px;
    background: var(--cell);
    color: var(--text);
    cursor: pointer;
    font: inherit;
    transition: border-color 0.15s, transform 0.15s;
  }
  .card:hover:not(:disabled) { border-color: var(--accent); transform: translateY(-1px); }
  .card.selected { border-color: var(--accent); background: var(--cell-open); }
  .card:disabled { cursor: default; opacity: 0.6; }
  .icon { font-size: 1.9rem; line-height: 1.2; }
  .name { font-weight: 600; font-size: 0.9rem; max-width: 100%; overflow-wrap: anywhere; text-align: center; line-height: 1.15; }
  .badge {
    align-self: stretch;
    margin: 4px -2px -2px;
    padding: 3px 0;
    border-radius: 0 0 9px 9px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: white;
    background: #6b7080;
  }
  .badge[data-level='0'] { background: #3f9d5a; }
  .badge[data-level='1'] { background: #6aa84f; }
  .badge[data-level='2'] { background: #d6a21e; }
  .badge[data-level='3'] { background: #e07b39; }
  .badge[data-level='4'] { background: #d1495b; }
  .badge[data-level='5'] { background: #8e5bd8; }
  .badge.two-players { background: var(--accent); }
  .badge.online { background: #2a9d8f; }
  .make { justify-content: center; padding-bottom: 10px; border-style: dashed; }
  .make .icon { opacity: 0.7; }
  .edit {
    position: absolute;
    top: 4px;
    right: 4px;
    width: 24px;
    height: 24px;
    padding: 0;
    border: none;
    border-radius: 50%;
    background: var(--panel);
    color: var(--text);
    cursor: pointer;
    font-size: 0.85rem;
  }
  .edit:hover:not(:disabled) { background: var(--accent); color: white; }
  /* the description: a tooltip above the card while it is hovered or focused */
  .tip {
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    z-index: 10;
    width: 200px;
    transform: translate(-50%, 4px);
    padding: 8px 10px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--panel);
    color: var(--text);
    box-shadow: 0 6px 20px rgb(0 0 0 / 0.35);
    font-size: 0.8rem;
    line-height: 1.35;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.12s, transform 0.12s;
  }
  .tip.left { left: 0; transform: translate(0, 4px); }
  .tip.right { left: auto; right: 0; transform: translate(0, 4px); }
  .slot:hover .tip, .card:focus-visible ~ .tip { opacity: 1; transform: translate(-50%, 0); }
  /* touch screens have no hover (a tap selects the card at once): the page shows the description under the gallery instead */
  @media (hover: none) {
    .tip { display: none; }
  }
  .slot:hover .tip.left, .card:focus-visible ~ .tip.left, .slot:hover .tip.right, .card:focus-visible ~ .tip.right { transform: translate(0, 0); }
</style>
