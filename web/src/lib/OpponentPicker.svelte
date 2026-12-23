<script lang="ts">
  // The opponent gallery: a card per character (icon, name, difficulty at the bottom), the player's own opponents, and
  // a card to make a new one.
  import { DIFFICULTIES, type Opponent } from './opponents'

  interface Props {
    opponents: Opponent[]
    selected: string
    disabled: boolean
    onselect: (id: string) => void
    onmake: () => void
  }
  let { opponents, selected, disabled, onselect, onmake }: Props = $props()

  // Beginner green ... Master purple; custom grey
  const level = (d: string) => DIFFICULTIES.indexOf(d)
</script>

<div class="gallery" role="radiogroup" aria-label="Opponent">
  {#each opponents as o (o.id)}
    <button
      class={['card', { selected: o.id === selected }]}
      role="radio"
      aria-checked={o.id === selected}
      {disabled}
      data-opponent={o.id}
      onclick={() => onselect(o.id)}
    >
      <span class="icon" aria-hidden="true">{o.icon}</span>
      <span class="name">{o.name}</span>
      <span class="badge" data-level={level(o.difficulty)}>{o.difficulty}</span>
    </button>
  {/each}
  <button class="card make" {disabled} onclick={onmake} data-testid="make-opponent">
    <span class="icon" aria-hidden="true">＋</span>
    <span class="name">Make your own</span>
  </button>
</div>

<style>
  .gallery {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
  }
  .card {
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
    overflow: hidden;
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
    margin-top: 4px;
    padding: 3px 0;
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
  .make { justify-content: center; padding-bottom: 10px; border-style: dashed; }
  .make .icon { opacity: 0.7; }
</style>
