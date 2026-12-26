// An online game between two players: who sits where, whose move it is, and keeping both copies of the game the same.
//
// The room knows nothing about relays or the page. It sends and receives plain messages through a Transport
// (transport.ts) and reports every change to its listeners; the page saves `room.data` so a reload can continue.
//
// Seating: the host makes the room (and the code). The first guest to send `join` gets the other seat and the host
// answers `start`; from then on each side listens only to the other's key, so nobody else who knows the code can make
// moves. A second guest is told `full`.
//
// Keeping both copies the same: the game is its list of moves. A move is accepted only if it is the next one (`ply`), by
// the side to move, and legal. Every change of a round (a move, an undo, a resignation) counts up `seq`; the players
// compare (round, seq) in regular pings and after any reconnect, and whoever is behind asks for a `sync` (the whole
// state) and takes it if it is newer. Equal but different (which needs both to change at the same moment) is settled in
// the host's favour. Chat lines have ids, so repeats are dropped, and the last 50 of each player go along in every sync.
//
// X (side 1) always moves first. Rounds (rematches) alternate the sides: the host plays `firstHostSide` in even rounds.

import type { Transport } from './transport'

export type Side = 1 | 2
export type Phase = 'hosting' | 'joining' | 'playing' | 'full' | 'left'

export interface ChatLine {
  id: string
  /** 'note' is a line from the game itself ("Sam joined") */
  from: 'me' | 'them' | 'note'
  text: string
  at: number
}

/** everything a room needs to continue after a reload */
export interface RoomData {
  version: 1
  code: string
  role: 'host' | 'guest'
  /** this player's Nostr secret key (hex); made for this game only */
  secretKey: string
  myKey: string
  /** a guest from a link: the start of the host's key, so a guest only sits down with the real host */
  hostPrefix: string | null
  opponentKey: string | null
  firstHostSide: Side
  round: number
  seq: number
  moves: number[]
  /** the side that resigned this round */
  resigned: Side | null
  /** Nova's analysis (the evaluation bar and move grades) for both players: the host's choice, changed only if both agree */
  analysis: boolean
  chat: ChatLine[]
  myName: string
  opponentName: string
  phase: Phase
}

export interface Rules {
  /** true if every move of the list is legal in turn (a finished game takes no more moves) */
  valid(moves: number[]): boolean
}

export const MAX_CHAT_LENGTH = 300
/** chat lines of each player sent along in a sync */
const SYNC_CHAT = 50
/** a player counts as online if a message from them arrived this recently */
export const ONLINE_MS = 40_000
export const PING_MS = 15_000
export const JOIN_RETRY_MS = 3_000
/** opponent chat lines allowed in CHAT_WINDOW_MS; more are dropped */
const CHAT_BURST = 5
const CHAT_WINDOW_MS = 3_000

const sideToMove = (moves: number[]): Side => (moves.length % 2 === 0 ? 1 : 2)
const isInt = (v: unknown, lo: number, hi: number): v is number => Number.isInteger(v) && (v as number) >= lo && (v as number) <= hi
const isMoves = (v: unknown): v is number[] => Array.isArray(v) && v.length <= 81 && v.every((c) => isInt(c, 0, 80))
const isSide = (v: unknown): v is Side => v === 1 || v === 2
const cleanName = (v: unknown) => (typeof v === 'string' ? v.trim().slice(0, 24) : '')
export const cleanChat = (text: string) => text.replace(/\s+/g, ' ').trim().slice(0, MAX_CHAT_LENGTH)

let idCounter = 0
const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}-${(idCounter++).toString(36)}`

export function hostData(code: string, secretKey: string, myKey: string, side: Side, name: string, analysis = false): RoomData {
  return { ...base(code, 'host', secretKey, myKey, null, side, name, 'hosting'), analysis }
}

export function guestData(code: string, secretKey: string, myKey: string, hostPrefix: string | null, name: string): RoomData {
  return base(code, 'guest', secretKey, myKey, hostPrefix, 1, name, 'joining')
}

function base(code: string, role: 'host' | 'guest', secretKey: string, myKey: string, hostPrefix: string | null, side: Side, name: string, phase: Phase): RoomData {
  return { version: 1, code, role, secretKey, myKey, hostPrefix, opponentKey: null, firstHostSide: side, round: 0, seq: 0, moves: [], resigned: null, analysis: false, chat: [], myName: cleanName(name), opponentName: '', phase }
}

export class Room {
  data: RoomData
  /** an undo asked for and not yet answered: by whom, at which ply, back to how many moves */
  undoRequest: { from: 'me' | 'them'; ply: number; target: number } | null = null
  /** a rematch asked for and not yet answered */
  rematchRequest: { from: 'me' | 'them'; round: number } | null = null
  /** turning the analysis on or off, asked for and not yet answered */
  analysisRequest: { from: 'me' | 'them'; on: boolean } | null = null
  /** when the last message from the opponent arrived (0: never, since this page was loaded) */
  opponentSeenAt = 0
  connected = 0

  private transport: Transport | null = null
  private listeners: (() => void)[] = []
  private lastPing = 0
  private lastJoin = 0
  private chatTimes: number[] = []

  constructor(data: RoomData, private rules: Rules, private now: () => number = Date.now) {
    this.data = data
  }

  // ---- what the page reads ----

  get opponentSide(): Side {
    return (3 - this.mySide) as Side
  }
  get mySide(): Side {
    const hostSide = this.data.round % 2 === 0 ? this.data.firstHostSide : ((3 - this.data.firstHostSide) as Side)
    return this.data.role === 'host' ? hostSide : ((3 - hostSide) as Side)
  }
  get toMove(): Side {
    return sideToMove(this.data.moves)
  }
  get myTurn(): boolean {
    return this.data.phase === 'playing' && this.data.resigned === null && this.toMove === this.mySide
  }
  get opponentOnline(): boolean {
    return this.opponentSeenAt > 0 && this.now() - this.opponentSeenAt < ONLINE_MS
  }
  get opponentLabel(): string {
    return this.data.opponentName || (this.data.role === 'host' ? 'Your friend' : 'The host')
  }

  onChange(listener: () => void): () => void {
    this.listeners.push(listener)
    return () => (this.listeners = this.listeners.filter((l) => l !== listener))
  }

  // ---- connecting ----

  attach(transport: Transport) {
    this.transport = transport
    transport.onMessage((from, message) => this.receive(from, message))
    transport.onConnection((connected) => {
      const was = this.connected
      this.connected = connected
      if (connected > 0 && was === 0) this.hello()
      this.emit()
    })
  }

  detach() {
    this.transport?.close()
    this.transport = null
  }

  /** after (re)connecting: ask to join, or catch up with the other player */
  hello() {
    if (this.data.phase === 'joining') this.sendJoin()
    else if (this.data.phase === 'playing') {
      this.send({ t: 'syncRequest' })
      this.sendSync()
    }
  }

  /** call every second or so: retries joining and keeps the other player informed */
  tick() {
    const now = this.now()
    if (this.data.phase === 'joining' && now - this.lastJoin >= JOIN_RETRY_MS) this.sendJoin()
    if (this.data.phase === 'playing' && now - this.lastPing >= PING_MS) {
      this.lastPing = now
      this.send({ t: 'ping', round: this.data.round, seq: this.data.seq, ply: this.data.moves.length })
    }
    this.emit() // the presence dot depends on the time
  }

  // ---- this player's actions ----

  /** plays a move of this player's; false if it is not their turn or the move is not legal */
  play(cell: number): boolean {
    if (!this.myTurn || !this.rules.valid([...this.data.moves, cell])) return false
    this.data.moves = [...this.data.moves, cell]
    this.data.seq++
    this.undoRequest = null
    this.send({ t: 'move', round: this.data.round, ply: this.data.moves.length - 1, cell })
    this.emit()
    return true
  }

  sendChat(text: string): boolean {
    const clean = cleanChat(text)
    if (!clean || this.data.phase !== 'playing') return false
    const line: ChatLine = { id: newId(), from: 'me', text: clean, at: this.now() }
    this.data.chat = [...this.data.chat, line]
    this.send({ t: 'chat', id: line.id, text: line.text, at: line.at })
    this.emit()
    return true
  }

  /** asks to take back this player's last move (and the opponent's reply to it, if there was one) */
  requestUndo(): boolean {
    const target = this.undoTarget()
    if (target === null || this.undoRequest) return false
    this.undoRequest = { from: 'me', ply: this.data.moves.length, target }
    this.send({ t: 'undoRequest', round: this.data.round, ply: this.data.moves.length, target })
    this.note('You asked to take back a move.')
    return true
  }

  /** how many moves are left after taking back this player's last move; null if there is none to take back */
  undoTarget(): number | null {
    if (this.data.phase !== 'playing' || this.data.resigned !== null) return null
    const n = this.data.moves.length
    const target = this.toMove === this.mySide ? n - 2 : n - 1
    return target >= 0 ? target : null
  }

  answerUndo(accept: boolean) {
    const request = this.undoRequest
    if (request?.from !== 'them') return
    this.undoRequest = null
    this.send({ t: 'undoReply', round: this.data.round, ply: request.ply, target: request.target, accept })
    if (accept && this.data.moves.length === request.ply) this.truncate(request.target)
    this.note(accept ? 'You allowed the take-back.' : 'You declined the take-back.')
  }

  requestRematch() {
    if (this.data.phase !== 'playing') return
    if (this.rematchRequest?.from === 'them' && this.rematchRequest.round === this.data.round) return this.answerRematch(true)
    if (this.rematchRequest?.from === 'me') return
    this.rematchRequest = { from: 'me', round: this.data.round }
    this.send({ t: 'rematchRequest', round: this.data.round })
    this.note('You asked for a new game.')
  }

  answerRematch(accept: boolean) {
    const request = this.rematchRequest
    if (request?.from !== 'them' || request.round !== this.data.round) return
    this.rematchRequest = null
    this.send({ t: 'rematchReply', round: request.round, accept })
    if (accept) this.newRound(request.round + 1, 'New game: you play ')
    else this.note('You declined a new game.')
  }

  /** asks to turn Nova's analysis on or off for both players */
  requestAnalysis(on: boolean): boolean {
    if (this.data.phase !== 'playing' || on === this.data.analysis) return false
    if (this.analysisRequest?.from === 'them' && this.analysisRequest.on === on) {
      this.answerAnalysis(true)
      return true
    }
    if (this.analysisRequest) return false
    this.analysisRequest = { from: 'me', on }
    this.send({ t: 'analysisRequest', on })
    this.note(on ? 'You asked to turn on the evaluation bar.' : 'You asked to turn off the evaluation bar.')
    return true
  }

  answerAnalysis(accept: boolean) {
    const request = this.analysisRequest
    if (request?.from !== 'them') return
    this.analysisRequest = null
    this.send({ t: 'analysisReply', on: request.on, accept })
    if (accept) this.setAnalysis(request.on, request.on ? 'Evaluation bar on.' : 'Evaluation bar off.')
    else this.note('You declined.')
  }

  resign() {
    if (this.data.phase !== 'playing' || this.data.resigned !== null) return
    this.data.resigned = this.mySide
    this.data.seq++
    this.send({ t: 'resign', round: this.data.round })
    this.note('You resigned.')
  }

  /** a line from the game in the chat ("You won"); the same line twice in a row is kept once */
  addNote(text: string) {
    const last = this.data.chat.at(-1)
    if (last?.from === 'note' && last.text === text) return
    this.note(text)
  }

  /** leaves the game for good; the page forgets the room */
  leave() {
    this.send({ t: 'leave' })
    this.data.phase = 'left'
    this.emit()
  }

  // ---- messages from the other side ----

  receive(from: string, raw: unknown) {
    if (from === this.data.myKey || typeof raw !== 'object' || raw === null) return
    const m = raw as Record<string, unknown>
    const d = this.data
    // seating, before anyone sits opposite
    if (d.role === 'host' && m.t === 'join') {
      if (d.opponentKey === null && d.phase === 'hosting') {
        d.opponentKey = from
        d.opponentName = cleanName(m.name)
        d.phase = 'playing'
        this.opponentSeenAt = this.now()
        this.sendStart()
        this.note(`${this.opponentLabel} joined. You play ${this.mySide === 1 ? 'X (first)' : 'O (second)'}.`)
      } else if (from === d.opponentKey) {
        this.opponentSeenAt = this.now()
        this.sendStart() // they missed it, or reloaded before it came
        this.sendSync()
      } else {
        this.send({ t: 'full', to: from })
      }
      return
    }
    if (d.role === 'guest' && d.phase === 'joining') {
      if (d.hostPrefix && !from.startsWith(d.hostPrefix)) return
      if (m.t === 'start' && m.guest === d.myKey && isSide(m.firstHostSide) && isInt(m.round, 0, 1e6) && isMoves(m.moves) && this.rules.valid(m.moves)) {
        d.opponentKey = from
        d.opponentName = cleanName(m.name)
        d.firstHostSide = m.firstHostSide
        d.round = m.round
        d.seq = isInt(m.seq, 0, 1e6) ? m.seq : m.moves.length
        d.moves = m.moves
        d.resigned = isSide(m.resigned) ? m.resigned : null
        d.analysis = m.analysis === true
        d.phase = 'playing'
        this.opponentSeenAt = this.now()
        this.note(`You joined ${this.opponentLabel}'s game. You play ${this.mySide === 1 ? 'X (first)' : 'O (second)'}.`)
      } else if (m.t === 'full' && m.to === d.myKey) {
        d.phase = 'full'
        this.emit()
      }
      return
    }
    if (from !== d.opponentKey) return
    this.opponentSeenAt = this.now()

    switch (m.t) {
      case 'move': {
        if (m.round !== d.round || !isInt(m.ply, 0, 80) || !isInt(m.cell, 0, 80)) break
        if (m.ply === d.moves.length && d.resigned === null && this.toMove === this.opponentSide && this.rules.valid([...d.moves, m.cell])) {
          d.moves = [...d.moves, m.cell]
          d.seq++
          this.undoRequest = null
        } else if (m.ply > d.moves.length) {
          this.send({ t: 'syncRequest' }) // something got lost on the way
        }
        break
      }
      case 'syncRequest':
        this.sendSync()
        break
      case 'sync':
        this.merge(m)
        break
      case 'ping': {
        if (!isInt(m.round, 0, 1e6) || !isInt(m.seq, 0, 1e6)) break
        const theirs = [m.round, m.seq]
        const mine = [d.round, d.seq]
        if (theirs[0] > mine[0] || (theirs[0] === mine[0] && theirs[1] > mine[1])) this.send({ t: 'syncRequest' })
        else if (theirs[0] < mine[0] || (theirs[0] === mine[0] && theirs[1] < mine[1]) || m.ply !== d.moves.length) this.sendSync()
        break
      }
      case 'undoRequest':
        if (m.round === d.round && m.ply === d.moves.length && isInt(m.target, 0, 80) && (m.target as number) < d.moves.length && d.resigned === null) {
          this.undoRequest = { from: 'them', ply: m.ply, target: m.target as number }
          this.note(`${this.opponentLabel} asks to take back a move.`)
        }
        break
      case 'undoReply': {
        const request = this.undoRequest
        if (request?.from !== 'me' || m.round !== d.round || m.ply !== request.ply) break
        this.undoRequest = null
        if (m.accept === true && d.moves.length === request.ply) {
          this.truncate(request.target)
          this.note(`${this.opponentLabel} allowed the take-back.`)
        } else if (m.accept !== true) {
          this.note(`${this.opponentLabel} declined the take-back.`)
        }
        break
      }
      case 'rematchRequest':
        if (m.round !== d.round) break
        if (this.rematchRequest?.from === 'me') {
          // both asked at once: that is a yes from both
          this.rematchRequest = null
          this.send({ t: 'rematchReply', round: d.round, accept: true })
          this.newRound(d.round + 1, 'New game: you play ')
        } else {
          this.rematchRequest = { from: 'them', round: d.round }
          this.note(`${this.opponentLabel} asks for a new game.`)
        }
        break
      case 'rematchReply':
        if (m.round !== d.round) break
        if (m.accept === true) this.newRound(d.round + 1, `${this.opponentLabel} agreed. New game: you play `)
        else if (this.rematchRequest?.from === 'me') {
          this.rematchRequest = null
          this.note(`${this.opponentLabel} declined a new game.`)
        }
        break
      case 'analysisRequest':
        if (typeof m.on !== 'boolean' || m.on === d.analysis) break
        if (this.analysisRequest?.from === 'me' && this.analysisRequest.on === m.on) {
          // both asked for the same at once: agreed
          this.analysisRequest = null
          this.send({ t: 'analysisReply', on: m.on, accept: true })
          this.setAnalysis(m.on, m.on ? 'Evaluation bar on.' : 'Evaluation bar off.')
        } else {
          this.analysisRequest = { from: 'them', on: m.on }
          this.note(`${this.opponentLabel} asks to turn ${m.on ? 'on' : 'off'} the evaluation bar.`)
        }
        break
      case 'analysisReply': {
        const request = this.analysisRequest
        if (request?.from !== 'me' || m.on !== request.on) break
        this.analysisRequest = null
        if (m.accept === true) this.setAnalysis(request.on, `${this.opponentLabel} agreed. Evaluation bar ${request.on ? 'on' : 'off'}.`)
        else this.note(`${this.opponentLabel} declined.`)
        break
      }
      case 'resign':
        if (m.round === d.round && d.resigned === null) {
          d.resigned = this.opponentSide
          d.seq++
          this.note(`${this.opponentLabel} resigned.`)
        }
        break
      case 'chat':
        this.receiveChat(m)
        break
      case 'leave':
        d.phase = 'left'
        this.note(`${this.opponentLabel} left the game.`)
        break
    }
    this.emit()
  }

  // ---- internals ----

  private receiveChat(m: Record<string, unknown>) {
    if (typeof m.id !== 'string' || typeof m.text !== 'string' || m.id.length > 64) return
    if (this.data.chat.some((l) => l.id === m.id)) return
    const now = this.now()
    this.chatTimes = this.chatTimes.filter((t) => now - t < CHAT_WINDOW_MS)
    if (this.chatTimes.length >= CHAT_BURST) return
    this.chatTimes.push(now)
    const text = cleanChat(m.text)
    if (text) this.data.chat = [...this.data.chat, { id: m.id, from: 'them', text, at: isInt(m.at, 0, 1e14) ? m.at : now }]
  }

  private merge(m: Record<string, unknown>) {
    const d = this.data
    if (typeof m.name === 'string') d.opponentName = cleanName(m.name) || d.opponentName
    // their chat lines we missed
    if (Array.isArray(m.chat)) {
      const known = new Set(d.chat.map((l) => l.id))
      const added: ChatLine[] = []
      for (const l of m.chat.slice(-SYNC_CHAT)) {
        if (l && typeof l.id === 'string' && typeof l.text === 'string' && !known.has(l.id) && cleanChat(l.text)) {
          added.push({ id: l.id, from: 'them', text: cleanChat(l.text), at: isInt(l.at, 0, 1e14) ? l.at : this.now() })
          known.add(l.id)
        }
      }
      if (added.length) d.chat = [...d.chat, ...added].sort((a, b) => a.at - b.at)
    }
    if (!isInt(m.round, 0, 1e6) || !isInt(m.seq, 0, 1e6) || !isMoves(m.moves) || !this.rules.valid(m.moves)) return
    const newer = m.round > d.round || (m.round === d.round && m.seq > d.seq)
    const tie = m.round === d.round && m.seq === d.seq && m.moves.join() !== d.moves.join()
    if (newer || (tie && d.role === 'guest')) {
      if (m.round !== d.round) {
        this.undoRequest = null
        this.rematchRequest = null
      }
      d.round = m.round
      d.seq = m.seq
      d.moves = m.moves
      d.resigned = isSide(m.resigned) ? m.resigned : null
      if (typeof m.analysis === 'boolean' && m.analysis !== d.analysis) {
        d.analysis = m.analysis
        this.analysisRequest = null
      }
      if (this.undoRequest && this.undoRequest.ply !== d.moves.length) this.undoRequest = null
    }
  }

  /** a change of the analysis counts as a change of the game (seq), so a player who missed it catches up in the next sync */
  private setAnalysis(on: boolean, text: string) {
    this.data.analysis = on
    this.data.seq++
    this.note(text)
  }

  private truncate(target: number) {
    this.data.moves = this.data.moves.slice(0, target)
    this.data.seq++
  }

  private newRound(round: number, notePrefix: string) {
    const d = this.data
    d.round = round
    d.seq = 0
    d.moves = []
    d.resigned = null
    this.undoRequest = null
    this.rematchRequest = null
    this.note(`${notePrefix}${this.mySide === 1 ? 'X (first)' : 'O (second)'}.`)
  }

  private note(text: string) {
    this.data.chat = [...this.data.chat, { id: newId(), from: 'note', text, at: this.now() }]
    this.emit()
  }

  private sendJoin() {
    this.lastJoin = this.now()
    this.send({ t: 'join', name: this.data.myName })
  }

  private sendStart() {
    const d = this.data
    this.send({ t: 'start', guest: d.opponentKey, name: d.myName, firstHostSide: d.firstHostSide, round: d.round, seq: d.seq, moves: d.moves, resigned: d.resigned, analysis: d.analysis })
  }

  private sendSync() {
    const d = this.data
    const mine = d.chat.filter((l) => l.from === 'me').slice(-SYNC_CHAT).map(({ id, text, at }) => ({ id, text, at }))
    this.send({ t: 'sync', name: d.myName, round: d.round, seq: d.seq, moves: d.moves, resigned: d.resigned, analysis: d.analysis, chat: mine })
  }

  private send(message: object) {
    this.transport?.send(message)
  }

  private emit() {
    for (const l of this.listeners) l()
  }
}
