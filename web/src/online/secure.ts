// What the relays see of a game, and what they do not.
//
// Both players derive two things from the join code: a room tag (a hash the relays use to route the game's messages;
// it reveals nothing about the code) and an AES-GCM key that encrypts every message. The relays only see the tag, the
// ciphertext and the (throwaway) keys that signed the messages.

const encoder = new TextEncoder()
const decoder = new TextDecoder()

const hex = (bytes: ArrayBuffer | Uint8Array) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, '0')).join('')

/** the tag the relays route a game's messages by: 32 hex digits of SHA-256 over the code */
export async function roomTag(code: string): Promise<string> {
  return hex(await crypto.subtle.digest('SHA-256', encoder.encode(`uttt-room:${code}`))).slice(0, 32)
}

/** the key that encrypts a game's messages: HKDF-SHA-256 over the code */
export async function roomKey(code: string): Promise<CryptoKey> {
  const material = await crypto.subtle.importKey('raw', encoder.encode(code), 'HKDF', false, ['deriveKey'])
  return crypto.subtle.deriveKey(
    { name: 'HKDF', hash: 'SHA-256', salt: encoder.encode('uttt-online-v1'), info: encoder.encode('message key') },
    material,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt'],
  )
}

function toBase64(bytes: Uint8Array): string {
  let s = ''
  for (const b of bytes) s += String.fromCharCode(b)
  return btoa(s)
}

function fromBase64(text: string): Uint8Array {
  const s = atob(text)
  const bytes = new Uint8Array(s.length)
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i)
  return bytes
}

/** a value as JSON, encrypted: base64 of a random 12-byte IV followed by the ciphertext */
export async function seal(key: CryptoKey, value: unknown): Promise<string> {
  const iv = crypto.getRandomValues(new Uint8Array(12))
  const data = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, encoder.encode(JSON.stringify(value))))
  const out = new Uint8Array(iv.length + data.length)
  out.set(iv)
  out.set(data, iv.length)
  return toBase64(out)
}

/** the value sealed with this key, or null if the text was not (wrong key, tampered with, or not ours at all) */
export async function open(key: CryptoKey, text: string): Promise<unknown> {
  try {
    const bytes = fromBase64(text)
    if (bytes.length < 13) return null
    const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: bytes.slice(0, 12) }, key, bytes.slice(12))
    return JSON.parse(decoder.decode(plain))
  } catch {
    return null
  }
}
