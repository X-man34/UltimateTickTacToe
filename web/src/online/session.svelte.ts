// The page's side of an online game: makes or joins a room, connects it to the relays, saves it so a reload continues,
// keeps its clock running, and offers a plain snapshot (`view`) for the page to show. One online game at a time.

import { generateSecretKey, getPublicKey } from 'nostr-tools/pure'
import { joinLink, newCode } from './code'
import { guestData, hostData, Room, type ChatLine, type Phase, type RoomData, type Rules, type Side } from './room'
import { connectNostr, toHex, type Transport } from './transport'

const STORAGE = 'uttt.online'

export interface OnlineView {
  code: string
  link: string
  role: 'host' | 'guest'
  phase: Phase
  mySide: Side
  myTurn: boolean
  moves: number[]
  round: number
  resigned: Side | null
  opponentLabel: string
  opponentOnline: boolean
  chat: ChatLine[]
  undoRequest: Room['undoRequest']
  rematchRequest: Room['rematchRequest']
  /** Nova's analysis for both players, and a pending request to change it */
  analysis: boolean
  analysisRequest: Room['analysisRequest']
  canUndo: boolean
  /** relays connected, of how many */
  connected: number
  relays: number
}

/** how the page connects a room; tests and the e2e test can swap it */
export type Connect = (code: string, secretKey: string) => Promise<Transport>

export class OnlineSession {
  view = $state<OnlineView | null>(null)
  private room: Room | null = null
  private timer: ReturnType<typeof setInterval> | null = null
  private relays = 0

  constructor(private rules: Rules, private connect: Connect = connectNostr) {}

  /** the saved game, if there is one (after a reload) */
  restore(): boolean {
    try {
      const data = JSON.parse(localStorage.getItem(STORAGE) ?? 'null') as RoomData | null
      if (data?.version !== 1 || data.phase === 'left' || data.phase === 'full') return false
      void this.open(data)
      return true
    } catch {
      return false
    }
  }

  /** the code of the saved game, without opening it */
  static savedCode(): string | null {
    try {
      return (JSON.parse(localStorage.getItem(STORAGE) ?? 'null') as RoomData | null)?.code ?? null
    } catch {
      return null
    }
  }

  async host(side: Side, name: string, analysis = false) {
    const secret = generateSecretKey()
    await this.open(hostData(newCode(), toHex(secret), getPublicKey(secret), side, name, analysis))
  }

  async join(code: string, hostPrefix: string | null, name: string) {
    const secret = generateSecretKey()
    await this.open(guestData(code, toHex(secret), getPublicKey(secret), hostPrefix, name))
  }

  get active(): boolean {
    return this.room !== null
  }

  // what the player does; each is ignored when it does not apply
  play = (cell: number) => this.room?.play(cell) ?? false
  sendChat = (text: string) => this.room?.sendChat(text) ?? false
  requestUndo = () => this.room?.requestUndo()
  answerUndo = (accept: boolean) => this.room?.answerUndo(accept)
  requestRematch = () => this.room?.requestRematch()
  answerRematch = (accept: boolean) => this.room?.answerRematch(accept)
  requestAnalysis = (on: boolean) => this.room?.requestAnalysis(on)
  answerAnalysis = (accept: boolean) => this.room?.answerAnalysis(accept)
  resign = () => this.room?.resign()
  note = (text: string) => this.room?.addNote(text)

  /** leaves the game for good (tells the other player) and forgets it */
  leave() {
    this.room?.leave()
    this.close()
    localStorage.removeItem(STORAGE)
  }

  /** disconnects without leaving (the page is going away, or another game replaces this one) */
  close() {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
    this.room?.detach()
    this.room = null
    this.view = null
  }

  private async open(data: RoomData) {
    this.close()
    const room = new Room(data, this.rules)
    this.room = room
    room.onChange(() => this.update())
    this.update()
    const transport = await this.connect(data.code, data.secretKey)
    if (this.room !== room) return transport.close() // replaced while connecting
    transport.onConnection((_, total) => (this.relays = total))
    room.attach(transport)
    this.timer = setInterval(() => room.tick(), 1000)
  }

  private update() {
    const room = this.room
    if (!room) return
    const d = room.data
    localStorage.setItem(STORAGE, JSON.stringify(d))
    this.view = {
      code: d.code,
      link: joinLink(location.href.split('#')[0], d.code, d.role === 'host' ? d.myKey : (d.opponentKey ?? d.myKey)),
      role: d.role,
      phase: d.phase,
      mySide: room.mySide,
      myTurn: room.myTurn,
      moves: [...d.moves],
      round: d.round,
      resigned: d.resigned,
      opponentLabel: room.opponentLabel,
      opponentOnline: room.opponentOnline,
      chat: [...d.chat],
      undoRequest: room.undoRequest,
      rematchRequest: room.rematchRequest,
      analysis: d.analysis === true,
      analysisRequest: room.analysisRequest,
      canUndo: room.undoTarget() !== null && !room.undoRequest,
      connected: room.connected,
      relays: this.relays,
    }
  }
}
