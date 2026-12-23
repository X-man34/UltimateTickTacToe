<script lang="ts">
  // The 9x9 board: nine sub boards of nine cells. Cell index = sub board * 9 + cell in the sub board (row major), the
  // engine's numbering.
  interface Props {
    cells: number[] // 0 empty, 1 X, 2 O
    subBoards: number[] // 0 open, 1 X, 2 O, 3 drawn
    active: number // bit mask of the sub boards the player to move may play in
    legal: Set<number>
    lastMove: number | null
    /** cells to mark while the engine thinks (its favourite moves) */
    hints: Map<number, number>
    /** a cell to outline (the move hovered in the move list) */
    highlight: number | null
    disabled: boolean
    onplay: (cell: number) => void
  }
  let { cells, subBoards, active, legal, lastMove, hints, highlight, disabled, onplay }: Props = $props()

  const mark = (v: number) => (v === 1 ? 'X' : v === 2 ? 'O' : '')
  const cellsOf = (major: number) => Array.from({ length: 9 }, (_, minor) => major * 9 + minor)
</script>

<div class="board" role="grid" aria-label="Ultimate tic tac toe board">
  {#each Array(9) as _, major}
    <div
      class={['sub', {
        active: (active >> major) & 1,
        'won-x': subBoards[major] === 1,
        'won-o': subBoards[major] === 2,
        drawn: subBoards[major] === 3,
      }]}
    >
      {#each cellsOf(major) as cell}
        <button
          class={['cell', {
            x: cells[cell] === 1,
            o: cells[cell] === 2,
            last: lastMove === cell,
            highlight: highlight === cell,
            playable: !disabled && legal.has(cell),
          }]}
          disabled={disabled || !legal.has(cell)}
          aria-label={`cell ${cell}${cells[cell] ? ', ' + mark(cells[cell]) : ''}`}
          data-cell={cell}
          onclick={() => onplay(cell)}
        >
          {mark(cells[cell])}
          {#if hints.has(cell) && !cells[cell]}
            <span class="hint" style:opacity={0.2 + 0.8 * (hints.get(cell) ?? 0)}></span>
          {/if}
        </button>
      {/each}
      {#if subBoards[major] === 1 || subBoards[major] === 2}
        <div class="big">{mark(subBoards[major])}</div>
      {/if}
    </div>
  {/each}
</div>

<style>
  /* every row and column is a fixed share (minmax(0, 1fr)), so the letters can never stretch a cell */
  .board {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    grid-template-rows: repeat(3, minmax(0, 1fr));
    gap: 10px;
    width: min(86vw, 560px);
    aspect-ratio: 1;
    background: var(--grid);
    padding: 10px;
    border-radius: 12px;
  }
  .sub {
    position: relative;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    grid-template-rows: repeat(3, minmax(0, 1fr));
    min-width: 0;
    min-height: 0;
    gap: 3px;
    background: var(--line);
    border-radius: 6px;
    padding: 3px;
    transition: box-shadow 0.2s;
  }
  .sub.active {
    box-shadow: 0 0 0 3px var(--accent);
  }
  .sub.drawn {
    opacity: 0.45;
  }
  .cell {
    position: relative;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    display: grid;
    place-items: center;
    border: none;
    border-radius: 3px;
    background: var(--cell);
    font: 700 clamp(14px, 3.6vw, 26px) / 1 system-ui, sans-serif;
    color: var(--text);
    padding: 0;
    cursor: default;
  }
  .cell.x { color: var(--x); }
  .cell.o { color: var(--o); }
  .cell.playable { cursor: pointer; background: var(--cell-open); }
  .cell.playable:hover { background: var(--cell-hover); }
  .cell.last { outline: 2px solid var(--last); outline-offset: -2px; }
  .cell.highlight { outline: 3px solid var(--accent); outline-offset: -3px; }
  .cell:disabled { color: inherit; }
  .cell.x:disabled { color: var(--x); }
  .cell.o:disabled { color: var(--o); }
  .hint {
    position: absolute;
    inset: 30%;
    border-radius: 50%;
    background: var(--accent);
    pointer-events: none;
  }
  .big {
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    font: 800 clamp(48px, 14vw, 120px) / 1 system-ui, sans-serif;
    background: color-mix(in srgb, var(--grid) 55%, transparent);
    border-radius: 6px;
    pointer-events: none;
  }
  .won-x .big { color: var(--x); }
  .won-o .big { color: var(--o); }
</style>
