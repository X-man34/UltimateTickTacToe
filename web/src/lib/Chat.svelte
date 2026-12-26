<script lang="ts">
  // The chat of an online game: the messages (and the game's own notes, like "Ben joined"), a box to write in and a few
  // one-tap phrases. Text is always shown as text, never as HTML.
  import { tick } from 'svelte'
  import { MAX_CHAT_LENGTH, type ChatLine } from '../online/room'

  interface Props {
    lines: ChatLine[]
    opponentLabel: string
    /** false while there is nobody to write to yet */
    enabled: boolean
    onsend: (text: string) => boolean
  }
  let { lines, opponentLabel, enabled, onsend }: Props = $props()

  /** as many as fit on one line, on a phone too */
  const PHRASES = ['Good luck!', 'Nice move', 'Oops', 'Good game']
  let text = $state('')
  let list: HTMLElement

  // keep the newest message in view
  $effect(() => {
    void lines.length
    void tick().then(() => list?.scrollTo({ top: list.scrollHeight }))
  })

  function send(message: string) {
    if (onsend(message)) text = ''
  }
</script>

<div class="chat" data-testid="chat">
  <ol class="lines" bind:this={list} aria-live="polite" data-testid="chat-lines">
    {#each lines as line (line.id)}
      <li class={line.from}>
        {#if line.from === 'note'}{line.text}{:else}<span class="who">{line.from === 'me' ? 'You' : opponentLabel}</span>{line.text}{/if}
      </li>
    {:else}
      <li class="note">{enabled ? 'Say hello!' : 'The chat opens when your friend joins.'}</li>
    {/each}
  </ol>
  <div class="phrases" data-testid="chat-phrases">
    {#each PHRASES as p}<button type="button" disabled={!enabled} onclick={() => send(p)}>{p}</button>{/each}
  </div>
  <form class="write" onsubmit={(e) => { e.preventDefault(); send(text) }}>
    <input bind:value={text} maxlength={MAX_CHAT_LENGTH} placeholder={enabled ? 'Message…' : ''} disabled={!enabled} enterkeyhint="send" aria-label="Message" data-testid="chat-input" />
    <button class="primary" disabled={!enabled || !text.trim()} data-testid="chat-send">Send</button>
  </form>
</div>

<style>
  .chat { display: flex; flex-direction: column; gap: 8px; min-height: 0; }
  .lines {
    list-style: none;
    margin: 0;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-height: 90px;
    max-height: 260px;
    overflow-y: auto;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--cell);
    font-size: 0.9rem;
    overflow-wrap: anywhere;
  }
  li { line-height: 1.35; }
  .who { font-weight: 700; margin-right: 6px; }
  .me .who { color: var(--accent); }
  .them .who { color: var(--last); }
  .note { font-size: 0.8rem; opacity: 0.65; font-style: italic; }
  /* one line: the phrases share the width */
  .phrases { display: flex; gap: 4px; }
  .phrases button { flex: 1 1 0; min-width: 0; font-size: 0.78rem; padding: 5px 4px; border-radius: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .write { display: flex; gap: 6px; }
  .write input { flex: 1; min-width: 0; font: inherit; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--line); background: var(--cell); color: var(--text); }
  button { font: inherit; padding: 6px 12px; border-radius: 8px; border: 1px solid var(--line); background: var(--cell); color: var(--text); cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: default; }
  .primary { background: var(--accent); border-color: var(--accent); color: white; font-weight: 600; }
</style>
