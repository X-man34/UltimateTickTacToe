// How the messages of an online game travel: a Transport sends a game's messages to the other player and hands over the
// ones that arrive, each with the key that signed it. The Room (room.ts) decides what they mean.
//
// The real one uses public Nostr relays (https://nostr.com): open WebSocket servers that pass small signed JSON
// "events" on to whoever subscribed to them. Our events are ephemeral (kind 20000-29999: relayed, never stored), tagged
// with the game's room tag and encrypted with its key (secure.ts). Several relays are used at once; an event that comes
// in through more than one is handed over once. A MemoryHub stands in for the relays in tests.

import { SimplePool } from 'nostr-tools/pool'
import { finalizeEvent, getPublicKey } from 'nostr-tools/pure'
import defaultRelays from './relays.json'
import { open, roomKey, roomTag, seal } from './secure'

export interface Transport {
  /** this player's public key (hex): what the other player sees as the sender of these messages */
  readonly pubkey: string
  /** sends a message to everyone in the game (messages from one transport arrive in the order they were sent) */
  send(message: object): void
  /** called for every message that arrives, including this transport's own (the room ignores those) */
  onMessage(handler: (from: string, message: unknown) => void): void
  /** called when the number of connected relays changes */
  onConnection(handler: (connected: number, total: number) => void): void
  close(): void
}

/** the ephemeral event kind of our messages */
export const KIND = 25817

/** the relays: `?relays=wss://a,wss://b` in the page's address (for tests), else relays.json */
export function relayList(search = typeof location === 'undefined' ? '' : location.search): string[] {
  const override = new URLSearchParams(search).get('relays')
  if (override) return override.split(',').map((r) => r.trim()).filter(Boolean)
  return defaultRelays
}

export const toHex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
export const fromHex = (text: string) => new Uint8Array((text.match(/../g) ?? []).map((h) => parseInt(h, 16)))

/** connects to the relays for the game with this code, signing with this secret key (hex) */
export async function connectNostr(code: string, secretKeyHex: string, relays = relayList()): Promise<Transport> {
  const secretKey = fromHex(secretKeyHex)
  const pubkey = getPublicKey(secretKey)
  const [tag, key] = await Promise.all([roomTag(code), roomKey(code)])
  const pool = new SimplePool({ enableReconnect: true, enablePing: true })
  const messageHandlers: ((from: string, message: unknown) => void)[] = []
  const connectionHandlers: ((connected: number, total: number) => void)[] = []
  const seen = new Set<string>()

  const sub = pool.subscribeMany(relays, { kinds: [KIND], '#t': [tag], since: Math.floor(Date.now() / 1000) - 60 }, {
    onevent: (event) => {
      if (seen.has(event.id)) return
      seen.add(event.id)
      if (seen.size > 5000) seen.clear() // a game sends a few hundred messages; this only guards against a runaway
      void open(key, event.content).then((message) => {
        if (message !== null) for (const h of messageHandlers) h(event.pubkey, message)
      })
    },
  })

  // sending: encrypt, sign and publish one message after the other, so they leave in order
  let queue = Promise.resolve()
  const send = (message: object) => {
    queue = queue.then(async () => {
      const event = finalizeEvent({ kind: KIND, created_at: Math.floor(Date.now() / 1000), tags: [['t', tag]], content: await seal(key, message) }, secretKey)
      seen.add(event.id) // our own copy coming back from the relays is not news
      await Promise.any(pool.publish(relays, event)).catch(() => {
        // no relay took it (all offline); the room's regular sync catches the other player up later
      })
    })
  }

  let connected = -1
  const poll = setInterval(() => {
    const now = [...pool.listConnectionStatus().values()].filter(Boolean).length
    if (now !== connected) {
      connected = now
      for (const h of connectionHandlers) h(now, relays.length)
    }
  }, 500)

  return {
    pubkey,
    send,
    onMessage: (h) => void messageHandlers.push(h),
    onConnection: (h) => void connectionHandlers.push(h),
    close() {
      clearInterval(poll)
      sub.close()
      pool.close(relays)
    },
  }
}

/**
 * Relays in memory, for tests: every connected transport gets every message (its own too, as with real relays), a
 * moment later and as a copy. A transport can go offline (`online = false`): it neither sends nor receives until it is
 * back. `forge` delivers a message as if another key had sent it.
 */
export class MemoryHub {
  private members: { pubkey: string; online: boolean; handlers: ((from: string, message: unknown) => void)[] }[] = []
  /** every message sent through the hub, for assertions */
  log: { from: string; message: any }[] = []

  connect(pubkey: string): Transport & { online: boolean } {
    const member = { pubkey, online: true, handlers: [] as ((from: string, message: unknown) => void)[] }
    this.members.push(member)
    const hub = this
    const connectionHandlers: ((connected: number, total: number) => void)[] = []
    return {
      pubkey,
      get online() {
        return member.online
      },
      set online(value: boolean) {
        member.online = value
        for (const h of connectionHandlers) h(value ? 1 : 0, 1)
      },
      send(message) {
        if (member.online) hub.deliver(pubkey, message)
      },
      onMessage: (h) => void member.handlers.push(h),
      onConnection: (h) => {
        connectionHandlers.push(h)
        queueMicrotask(() => h(member.online ? 1 : 0, 1)) // like a real transport once its relays answer
      },
      close() {
        hub.members = hub.members.filter((m) => m !== member)
      },
    }
  }

  forge(from: string, message: object) {
    this.deliver(from, message)
  }

  private deliver(from: string, message: object) {
    this.log.push({ from, message: JSON.parse(JSON.stringify(message)) })
    const copy = JSON.stringify(message)
    for (const m of this.members) {
      if (!m.online) continue
      queueMicrotask(() => {
        if (m.online) for (const h of m.handlers) h(from, JSON.parse(copy))
      })
    }
  }
}
