<script lang="ts">
  // Who is winning, as the bot sees it: a vertical bar, X's share from the bottom (red), O's from the top (green).
  // A proved result takes over the whole bar: it fills with the winner's colour, glows, and shows a crown at the winner's
  // end (or an = in the middle for a forced draw).
  interface Props {
    /** -1 (O is winning) to 1 (X is winning) */
    xValue: number
    /** a proved result for X: 1 X wins by force, -1 O wins by force, 0 forced draw */
    proven: number | null
  }
  let { xValue, proven }: Props = $props()

  const share = $derived(proven !== null ? (proven + 1) / 2 : (Math.max(-1, Math.min(1, xValue)) + 1) / 2)
  const label = $derived(
    proven === 1 ? 'X has a forced win' : proven === -1 ? 'O has a forced win' : proven === 0 ? 'Forced draw' : `X ${Math.round(share * 100)}%`,
  )
</script>

<div
  class={['bar', { 'won-x': proven === 1, 'won-o': proven === -1, drawn: proven === 0 }]}
  title={label}
  aria-label={label}
  role="meter"
  aria-valuenow={Math.round(share * 100)}
  aria-valuemin="0"
  aria-valuemax="100"
  data-testid="eval-bar"
  data-proven={proven ?? ''}
>
  <div class="x" style:height={`${share * 100}%`}></div>
  {#if proven === 1 || proven === -1}
    <span class={['crown', proven === 1 ? 'at-x' : 'at-o']} aria-hidden="true">♛</span>
  {:else if proven === 0}
    <span class="crown at-middle" aria-hidden="true">=</span>
  {/if}
  <span class="end o">O</span>
  <span class="end x-label">X</span>
</div>

<style>
  .bar {
    position: relative;
    width: 22px;
    align-self: stretch;
    border-radius: 11px;
    background: var(--o);
    transition: box-shadow 0.3s;
  }
  .x {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    border-radius: 11px;
    background: var(--x);
    transition: height 0.4s;
  }
  .end {
    position: absolute;
    left: 0;
    right: 0;
    z-index: 1;
    text-align: center;
    font: 700 11px/1 system-ui, sans-serif;
    color: white;
  }
  .end.o { top: 6px; }
  .end.x-label { bottom: 6px; }
  /* a proved result: the bar glows in the winner's colour and a crown sits at their end */
  .won-x { animation: glow-x 1.6s ease-in-out infinite; }
  .won-o { animation: glow-o 1.6s ease-in-out infinite; }
  .drawn { box-shadow: 0 0 0 3px var(--accent); }
  .crown {
    position: absolute;
    left: 50%;
    z-index: 2;
    transform: translate(-50%, 0);
    width: 30px;
    height: 30px;
    display: grid;
    place-items: center;
    border-radius: 50%;
    font: 700 18px/1 system-ui, sans-serif;
    color: #1d1d24;
    background: #f2c14e;
    box-shadow: 0 0 0 3px var(--bg);
  }
  .crown.at-x { bottom: 22px; }
  .crown.at-o { top: 22px; }
  .crown.at-middle { top: 50%; transform: translate(-50%, -50%); background: var(--accent); color: white; }
  @keyframes glow-x { 50% { box-shadow: 0 0 14px 4px var(--x); } }
  @keyframes glow-o { 50% { box-shadow: 0 0 14px 4px var(--o); } }
</style>
