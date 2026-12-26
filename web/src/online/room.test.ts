import { readFileSync } from 'node:fs'
import { beforeAll, describe, expect, it } from 'vitest'
import { Game, initSync } from '../engine/pkg/single/uttt_wasm.js'
import { guestData, hostData, MAX_CHAT_LENGTH, ONLINE_MS, PING_MS, Room, type RoomData, type Rules, type Side } from './room'
import { wasmRules } from './rules'
import { MemoryHub } from './transport'

// the real rules: the wasm build the page uses
let rules: Rules
beforeAll(() => {
  initSync({ module: readFileSync(new URL('../engine/pkg/single/uttt_wasm_bg.wasm', import.meta.url)) })
  rules = wasmRules(() => new Game())
})

/** lets every message in flight arrive (and the answers to them) */
const settle = async () => {
  for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0))
}

const HOST = 'a'.repeat(64)
const GUEST = 'b'.repeat(64)
const STRANGER = 'c'.repeat(64)

/** a clock the test moves by hand */
function clock() {
  let t = 1_000_000
  return { now: () => t, advance: (ms: number) => (t += ms) }
}

/** a host (playing `side`) and a guest, seated opposite each other */
async function seated(side: Side = 1, analysis = false) {
  const hub = new MemoryHub()
  const time = clock()
  const host = new Room(hostData('K7M2Q-X9PDA', 'h', HOST, side, 'Ann', analysis), rules, time.now)
  const guest = new Room(guestData('K7M2Q-X9PDA', 'g', GUEST, HOST.slice(0, 16), 'Ben'), rules, time.now)
  const hostLink = hub.connect(HOST)
  const guestLink = hub.connect(GUEST)
  host.attach(hostLink)
  guest.attach(guestLink)
  await settle()
  return { hub, time, host, guest, hostLink, guestLink }
}

/** a legal move for whoever is to move in this room */
function someMove(room: Room): number {
  const game = new Game()
  for (const m of room.data.moves) game.play(m)
  const move = game.legal()[0]
  game.free()
  return move
}

describe('seating', () => {
  it('the first guest sits opposite the host, who chose X', async () => {
    const { host, guest } = await seated(1)
    expect(host.data.phase).toBe('playing')
    expect(guest.data.phase).toBe('playing')
    expect(host.mySide).toBe(1)
    expect(guest.mySide).toBe(2)
    expect(host.data.opponentName).toBe('Ben')
    expect(guest.data.opponentName).toBe('Ann')
    expect(host.myTurn).toBe(true)
    expect(guest.myTurn).toBe(false)
    expect(guest.data.chat.at(-1)?.text).toBe("You joined Ann's game. You play O (second).")
  })

  it('a host who chose O lets the guest start', async () => {
    const { host, guest } = await seated(2)
    expect(guest.mySide).toBe(1)
    expect(guest.myTurn).toBe(true)
  })

  it('a second guest is told the game is full, and cannot make moves', async () => {
    const { hub, host, guest } = await seated()
    const late = new Room(guestData('K7M2Q-X9PDA', 's', STRANGER, null, 'Cy'), rules)
    late.attach(hub.connect(STRANGER))
    await settle()
    expect(late.data.phase).toBe('full')
    hub.forge(STRANGER, { t: 'move', round: 0, ply: 0, cell: 40 })
    await settle()
    expect(host.data.moves).toEqual([])
    expect(guest.data.moves).toEqual([])
  })

  it('a guest from a link ignores anyone but the host in the link', async () => {
    const hub = new MemoryHub()
    const guest = new Room(guestData('K7M2Q-X9PDA', 'g', GUEST, HOST.slice(0, 16), 'Ben'), rules)
    guest.attach(hub.connect(GUEST))
    await settle()
    hub.forge(STRANGER, { t: 'start', guest: GUEST, name: 'Impostor', firstHostSide: 1, round: 0, seq: 0, moves: [] })
    await settle()
    expect(guest.data.phase).toBe('joining')
    // the real host, who comes online later, still gets the guest: the guest keeps asking
    const host = new Room(hostData('K7M2Q-X9PDA', 'h', HOST, 1, 'Ann'), rules)
    host.attach(hub.connect(HOST))
    guest.tick() // the test clock has not moved, so tick does not resend; hello does
    guest.hello()
    await settle()
    expect(guest.data.phase).toBe('playing')
    expect(guest.data.opponentName).toBe('Ann')
  })
})

describe('moves', () => {
  it('go back and forth and both copies stay the same', async () => {
    const { host, guest } = await seated()
    for (let i = 0; i < 10; i++) {
      const mover = i % 2 === 0 ? host : guest
      expect(mover.play(someMove(mover))).toBe(true)
      await settle()
    }
    expect(guest.data.moves).toEqual(host.data.moves)
    expect(guest.data.seq).toBe(10)
    expect(host.data.seq).toBe(10)
  })

  it('a player cannot move out of turn or make an illegal move', async () => {
    const { host, guest } = await seated()
    expect(guest.play(40)).toBe(false) // not the guest's turn
    expect(host.play(81)).toBe(false) // no such cell
    expect(host.play(40)).toBe(true)
    await settle()
    expect(guest.play(40)).toBe(false) // taken
    expect(guest.play(0)).toBe(false) // not in the sub board X sent O to (the centre one)
    expect(guest.play(36)).toBe(true)
  })

  it('a move forged by someone else, or from the opponent out of turn, is ignored', async () => {
    const { hub, host, guest } = await seated()
    hub.forge(STRANGER, { t: 'move', round: 0, ply: 0, cell: 40 })
    hub.forge(GUEST, { t: 'move', round: 0, ply: 0, cell: 40 }) // the guest plays O, and X moves first
    await settle()
    expect(host.data.moves).toEqual([])
    expect(guest.data.moves).toEqual([])
  })

  it('the same move arriving twice (through two relays) counts once', async () => {
    const { host, guest } = await seated()
    host.play(40)
    await settle()
    guest.receive(HOST, { t: 'move', round: 0, ply: 0, cell: 40 })
    expect(guest.data.moves).toEqual([40])
    expect(guest.data.seq).toBe(1)
  })

  it('a move that arrives before the one before it makes the player ask to catch up', async () => {
    const { hub, host, guest, hostLink } = await seated()
    host.play(40)
    await settle()
    guest.play(36)
    await settle()
    hostLink.online = false // the host misses the guest's next reply...
    host.data.moves = [40, 36]
    hostLink.online = true
    // ...and instead sees a later move first: it asks for a sync, which fills in the gap
    const before = hub.log.length
    host.receive(GUEST, { t: 'move', round: 0, ply: 3, cell: 0 })
    expect(hub.log.slice(before).some((l) => l.message.t === 'syncRequest')).toBe(true)
  })

  it('a player who was offline catches up when back online', async () => {
    const { host, guest, guestLink } = await seated()
    host.play(40)
    await settle()
    guestLink.online = false
    guest.data.moves // the guest is offline: its move is lost on the way
    expect(guest.play(36)).toBe(true)
    await settle()
    expect(host.data.moves).toEqual([40])
    guestLink.online = true // reconnecting: the guest says hello and sends its state
    await settle()
    expect(host.data.moves).toEqual([40, 36])
    expect(host.myTurn).toBe(true)
  })

  it('regular pings notice when one side is behind', async () => {
    const { time, host, guest } = await seated()
    host.play(40)
    await settle()
    // the guest somehow missed it (no reconnect to trigger a sync)
    guest.data.moves = []
    guest.data.seq = 0
    time.advance(PING_MS)
    host.tick()
    await settle()
    expect(guest.data.moves).toEqual([40])
  })

  it('a reloaded page continues from its saved data', async () => {
    const { hub, host, guest } = await seated()
    host.play(40)
    await settle()
    const saved: RoomData = JSON.parse(JSON.stringify(guest.data))
    guest.detach()
    // meanwhile nothing happens; the page comes back
    const again = new Room(saved, rules)
    again.attach(hub.connect(GUEST))
    await settle()
    expect(again.data.phase).toBe('playing')
    expect(again.play(36)).toBe(true)
    await settle()
    expect(host.data.moves).toEqual([40, 36])
  })

  it('a finished game takes no more moves', async () => {
    const { host, guest } = await seated()
    // play random legal moves until the game is over
    let seed = 7
    const game = new Game()
    while (game.outcome() === 0) {
      const legal = game.legal()
      seed = (seed * 1103515245 + 12345) % 2147483648
      const move = legal[seed % legal.length]
      game.play(move)
      const mover = host.toMove === host.mySide ? host : guest
      expect(mover.play(move)).toBe(true)
      await settle()
    }
    game.free()
    expect(guest.data.moves).toEqual(host.data.moves)
    const next = host.toMove === host.mySide ? host : guest
    for (let cell = 0; cell < 81; cell++) expect(next.play(cell)).toBe(false)
  })
})

describe('presence', () => {
  it('the opponent is online while messages arrive, away after a silence', async () => {
    const { time, host, guest } = await seated()
    expect(host.opponentOnline).toBe(true)
    time.advance(ONLINE_MS + 1)
    expect(host.opponentOnline).toBe(false)
    time.advance(PING_MS)
    guest.tick()
    await settle()
    expect(host.opponentOnline).toBe(true)
  })
})

describe('take-backs', () => {
  it('an accepted take-back removes the asker\'s move (and the reply to it) on both sides', async () => {
    const { host, guest } = await seated()
    host.play(40)
    await settle()
    guest.play(36)
    await settle()
    // X asks after O replied: both moves go
    expect(host.requestUndo()).toBe(true)
    await settle()
    expect(guest.undoRequest).toMatchObject({ from: 'them', target: 0 })
    guest.answerUndo(true)
    await settle()
    expect(host.data.moves).toEqual([])
    expect(guest.data.moves).toEqual([])
    expect(host.data.seq).toBe(guest.data.seq)
    expect(host.myTurn).toBe(true)
  })

  it('right after moving, only that move goes', async () => {
    const { host, guest } = await seated()
    host.play(40)
    await settle()
    guest.play(36)
    await settle()
    guest.requestUndo()
    await settle()
    host.answerUndo(true)
    await settle()
    expect(host.data.moves).toEqual([40])
    expect(guest.data.moves).toEqual([40])
    expect(guest.myTurn).toBe(true)
  })

  it('a declined take-back changes nothing, and says so', async () => {
    const { host, guest } = await seated()
    host.play(40)
    await settle()
    host.requestUndo()
    await settle()
    guest.answerUndo(false)
    await settle()
    expect(host.data.moves).toEqual([40])
    expect(host.undoRequest).toBeNull()
    expect(host.data.chat.at(-1)?.text).toBe('Ben declined the take-back.')
  })

  it('there is nothing to take back before the first own move', async () => {
    const { host, guest } = await seated()
    expect(host.requestUndo()).toBe(false)
    host.play(40)
    await settle()
    expect(guest.requestUndo()).toBe(false) // O has not moved yet
  })
})

describe('new games', () => {
  it('a rematch both agree to starts a new round with the sides swapped', async () => {
    const { host, guest } = await seated(1)
    host.play(40)
    await settle()
    host.requestRematch()
    await settle()
    expect(guest.rematchRequest).toMatchObject({ from: 'them' })
    guest.answerRematch(true)
    await settle()
    for (const r of [host, guest]) {
      expect(r.data.round).toBe(1)
      expect(r.data.moves).toEqual([])
    }
    expect(host.mySide).toBe(2)
    expect(guest.mySide).toBe(1)
    expect(guest.myTurn).toBe(true)
  })

  it('two requests crossing on the way count as agreement, once', async () => {
    const { host, guest } = await seated(1)
    host.requestRematch()
    guest.requestRematch()
    await settle()
    expect(host.data.round).toBe(1)
    expect(guest.data.round).toBe(1)
    expect(host.mySide).toBe(2)
  })

  it('a resignation ends the round for both', async () => {
    const { host, guest } = await seated()
    host.play(40)
    await settle()
    guest.resign()
    await settle()
    expect(host.data.resigned).toBe(2)
    expect(guest.data.resigned).toBe(2)
    expect(host.myTurn).toBe(false)
    expect(host.play(someMove(host))).toBe(false)
  })

  it('leaving tells the other player', async () => {
    const { host, guest } = await seated()
    guest.leave()
    await settle()
    expect(host.data.phase).toBe('left')
    expect(host.data.chat.at(-1)?.text).toBe('Ben left the game.')
  })
})

describe('chat', () => {
  it('messages arrive once, trimmed and at most 300 characters', async () => {
    const { host, guest } = await seated()
    expect(host.sendChat('  good   luck!  ')).toBe(true)
    expect(host.sendChat('   ')).toBe(false)
    host.sendChat('x'.repeat(1000))
    await settle()
    const theirs = guest.data.chat.filter((l) => l.from === 'them')
    expect(theirs.map((l) => l.text.length)).toEqual([10, MAX_CHAT_LENGTH])
    expect(theirs[0].text).toBe('good luck!')
    // the same message again (a second relay) is dropped
    guest.receive(HOST, { t: 'chat', id: theirs[0].id, text: 'good luck!', at: theirs[0].at })
    expect(guest.data.chat.filter((l) => l.from === 'them')).toHaveLength(2)
  })

  it('is shown as text: markup stays as it was typed', async () => {
    const { host, guest } = await seated()
    host.sendChat('<img src=x onerror=alert(1)>')
    await settle()
    expect(guest.data.chat.at(-1)?.text).toBe('<img src=x onerror=alert(1)>')
  })

  it('only the opponent can write, and not too fast', async () => {
    const { hub, guest } = await seated()
    hub.forge(STRANGER, { t: 'chat', id: 'x1', text: 'spam', at: 1 })
    for (let i = 0; i < 20; i++) hub.forge(HOST, { t: 'chat', id: `flood${i}`, text: `flood ${i}`, at: 1 })
    await settle()
    const theirs = guest.data.chat.filter((l) => l.from === 'them')
    expect(theirs.some((l) => l.text === 'spam')).toBe(false)
    expect(theirs.length).toBeLessThanOrEqual(5)
  })

  it('a message sent while the other player was offline arrives with the next sync', async () => {
    const { host, guest, guestLink } = await seated()
    guestLink.online = false
    host.sendChat('are you there?')
    await settle()
    expect(guest.data.chat.some((l) => l.text === 'are you there?')).toBe(false)
    guestLink.online = true
    await settle()
    expect(guest.data.chat.some((l) => l.from === 'them' && l.text === 'are you there?')).toBe(true)
  })
})

describe('analysis (the evaluation bar and Nova\'s grades)', () => {
  it('is what the host chose, for both players', async () => {
    const on = await seated(1, true)
    expect(on.host.data.analysis).toBe(true)
    expect(on.guest.data.analysis).toBe(true)
    const off = await seated(1, false)
    expect(off.guest.data.analysis).toBe(false)
  })

  it('changes only when the other player agrees', async () => {
    const { host, guest } = await seated(1, false)
    expect(guest.requestAnalysis(true)).toBe(true)
    await settle()
    expect(host.data.analysis).toBe(false)
    expect(guest.data.analysis).toBe(false)
    expect(host.analysisRequest).toEqual({ from: 'them', on: true })
    host.answerAnalysis(true)
    await settle()
    expect(host.data.analysis).toBe(true)
    expect(guest.data.analysis).toBe(true)
    expect(guest.analysisRequest).toBeNull()
    // and off again, the other way round
    host.requestAnalysis(false)
    await settle()
    guest.answerAnalysis(true)
    await settle()
    expect(host.data.analysis).toBe(false)
    expect(guest.data.analysis).toBe(false)
    expect(host.data.seq).toBe(guest.data.seq)
  })

  it('a declined request changes nothing, and asking for what is already set does nothing', async () => {
    const { host, guest } = await seated(1, true)
    expect(guest.requestAnalysis(true)).toBe(false)
    guest.requestAnalysis(false)
    await settle()
    host.answerAnalysis(false)
    await settle()
    expect(host.data.analysis).toBe(true)
    expect(guest.data.analysis).toBe(true)
    expect(guest.analysisRequest).toBeNull()
    expect(guest.data.chat.at(-1)?.text).toBe('Ann declined.')
  })

  it('two requests for the same change crossing on the way count as agreement', async () => {
    const { host, guest } = await seated(1, false)
    host.requestAnalysis(true)
    guest.requestAnalysis(true)
    await settle()
    expect(host.data.analysis).toBe(true)
    expect(guest.data.analysis).toBe(true)
    expect(host.analysisRequest).toBeNull()
    expect(guest.analysisRequest).toBeNull()
  })

  it('a player who missed the change gets it with the next sync', async () => {
    const { host, guest, guestLink } = await seated(1, false)
    guest.requestAnalysis(true)
    await settle()
    guestLink.online = false // the guest misses the answer
    host.answerAnalysis(true)
    await settle()
    expect(guest.data.analysis).toBe(false)
    guestLink.online = true
    await settle()
    expect(guest.data.analysis).toBe(true)
  })

  it('stays as it was through a rematch', async () => {
    const { host, guest } = await seated(1, true)
    host.requestRematch()
    await settle()
    guest.answerRematch(true)
    await settle()
    expect(host.data.analysis).toBe(true)
    expect(guest.data.analysis).toBe(true)
  })
})
