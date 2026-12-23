<script lang="ts">
  // Who is winning, as the bot sees it: a vertical bar, X's share from the bottom (red), O's from the top (green).
  interface Props {
    /** -1 (O is winning) to 1 (X is winning) */
    xValue: number
    /** a proven result for X (1 won, 0 drawn, -1 lost), which fills the bar completely */
    proven: number | null
  }
  let { xValue, proven }: Props = $props()

  const share = $derived(proven !== null ? (proven + 1) / 2 : (Math.max(-1, Math.min(1, xValue)) + 1) / 2)
  const label = $derived(
    proven === 1 ? 'X has a forced win' : proven === -1 ? 'O has a forced win' : proven === 0 ? 'a forced draw' : `X ${Math.round(share * 100)}%`,
  )
</script>

<div class="bar" title={label} aria-label={label} role="meter" aria-valuenow={Math.round(share * 100)} aria-valuemin="0" aria-valuemax="100">
  <span class="end o">O</span>
  <div class="x" style:height={`${share * 100}%`}></div>
  <span class="end x-label">X</span>
</div>

<style>
  .bar {
    position: relative;
    width: 22px;
    align-self: stretch;
    border-radius: 11px;
    background: var(--o);
    overflow: hidden;
  }
  .x {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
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
</style>
