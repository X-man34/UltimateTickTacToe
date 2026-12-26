// A tiny Nostr relay for tests (NIP-01: EVENT, REQ, CLOSE): it passes every event on to the subscriptions whose filter
// matches, at once, and stores nothing, which is what public relays do with the ephemeral events online games use.
//   node tests/relay.mjs [port]        run it on its own (default port 7777)
//   import { startRelay } from './relay.mjs'; const relay = await startRelay(0); relay.url; relay.close()
import { WebSocketServer } from 'ws'

function matches(filter, event) {
  if (filter.ids && !filter.ids.includes(event.id)) return false
  if (filter.kinds && !filter.kinds.includes(event.kind)) return false
  if (filter.authors && !filter.authors.includes(event.pubkey)) return false
  if (filter.since && event.created_at < filter.since) return false
  if (filter.until && event.created_at > filter.until) return false
  for (const [key, values] of Object.entries(filter)) {
    if (!key.startsWith('#')) continue
    const name = key.slice(1)
    if (!event.tags.some((t) => t[0] === name && values.includes(t[1]))) return false
  }
  return true
}

export function startRelay(port = 7777) {
  return new Promise((resolve) => {
    const server = new WebSocketServer({ port, host: '127.0.0.1' })
    /** per connection: its subscriptions, id -> filters */
    const clients = new Map()
    let events = 0
    server.on('connection', (socket) => {
      const subs = new Map()
      clients.set(socket, subs)
      socket.on('close', () => clients.delete(socket))
      socket.on('message', (data) => {
        let message
        try {
          message = JSON.parse(String(data))
        } catch {
          return socket.send(JSON.stringify(['NOTICE', 'invalid JSON']))
        }
        const [type, ...rest] = message
        if (type === 'EVENT') {
          const event = rest[0]
          events++
          socket.send(JSON.stringify(['OK', event.id, true, '']))
          for (const [client, clientSubs] of clients) {
            for (const [id, filters] of clientSubs) {
              if (filters.some((f) => matches(f, event))) client.send(JSON.stringify(['EVENT', id, event]))
            }
          }
        } else if (type === 'REQ') {
          const [id, ...filters] = rest
          subs.set(id, filters)
          socket.send(JSON.stringify(['EOSE', id])) // nothing stored
        } else if (type === 'CLOSE') {
          subs.delete(rest[0])
        }
      })
    })
    server.on('listening', () => {
      const { port: actual } = server.address()
      resolve({
        url: `ws://127.0.0.1:${actual}`,
        get events() {
          return events
        },
        /** drops every connection (the clients reconnect on their own) */
        dropAll() {
          for (const client of clients.keys()) client.terminate()
        },
        close: () => new Promise((done) => server.close(() => done())),
      })
    })
  })
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const relay = await startRelay(Number(process.argv[2] ?? 7777))
  console.log(`relay listening on ${relay.url}`)
}
