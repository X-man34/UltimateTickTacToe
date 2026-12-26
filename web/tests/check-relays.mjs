// Checks which public Nostr relays can carry online games: for each relay, one connection subscribes to a random room
// tag, another publishes an ephemeral event of our kind with that tag, and the first must receive it.
//   node tests/check-relays.mjs                 the relays in src/online/relays.json
//   node tests/check-relays.mjs wss://a wss://b  other candidates
// Keep 3-4 relays that pass in src/online/relays.json.
import { readFileSync } from 'node:fs'
import { Relay, useWebSocketImplementation } from 'nostr-tools/relay'
import { finalizeEvent, generateSecretKey } from 'nostr-tools/pure'
import WebSocket from 'ws'

useWebSocketImplementation(WebSocket)
const KIND = 25817 // as in src/online/transport.ts
const relays = process.argv.length > 2 ? process.argv.slice(2) : JSON.parse(readFileSync(new URL('../src/online/relays.json', import.meta.url)))

async function check(url) {
  const started = Date.now()
  const tag = Math.random().toString(16).slice(2).padEnd(32, '0')
  let listener, sender
  try {
    listener = await Relay.connect(url)
    sender = await Relay.connect(url)
    const arrived = new Promise((resolve) => {
      listener.subscribe([{ kinds: [KIND], '#t': [tag] }], { onevent: () => resolve(true) })
      setTimeout(() => resolve(false), 8000)
    })
    await new Promise((r) => setTimeout(r, 500)) // let the subscription settle
    const event = finalizeEvent({ kind: KIND, created_at: Math.floor(Date.now() / 1000), tags: [['t', tag]], content: 'uttt relay check' }, generateSecretKey())
    await sender.publish(event)
    const ok = await arrived
    return ok ? `ok (${Date.now() - started} ms)` : 'FAILED: accepted the event but did not pass it on within 8 s'
  } catch (e) {
    return `FAILED: ${e?.message ?? e}`
  } finally {
    listener?.close()
    sender?.close()
  }
}

const results = await Promise.all(relays.map(async (url) => [url, await check(url)]))
for (const [url, result] of results) console.log(`${url.padEnd(32)} ${result}`)
const good = results.filter(([, r]) => r.startsWith('ok')).length
console.log(`${good} of ${relays.length} relays work${good < 2 ? ': online games need at least two working relays, find others' : ''}`)
process.exit(good >= 2 ? 0 : 1)
