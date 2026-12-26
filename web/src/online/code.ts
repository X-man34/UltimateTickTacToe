// Join codes and links for online games.
//
// A code is 10 characters from Crockford's base32 alphabet (no I, L, O or U, so nothing is easy to misread), shown as
// two groups of five: `K7M2Q-X9PDA`, 50 random bits. Everything else about a game comes from the code (see secure.ts), so
// the code is the only secret the two players share. The link carries it after the `#`, which browsers never send to
// the server: `https://site/#join=K7M2Q-X9PDA.3f9a1c0b2d4e5f60`. The part after the dot is the start of the host's key,
// which lets the guest ignore anyone else who knows the code and pretends to host; a code typed by hand has none.

export const ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
export const CODE_LENGTH = 10
/** hex digits of the host's key in a link */
export const HOST_PREFIX_LENGTH = 16

/** a new random code, formatted */
export function newCode(random: (n: number) => Uint8Array = (n) => crypto.getRandomValues(new Uint8Array(n))): string {
  const bytes = random(CODE_LENGTH)
  let raw = ''
  for (const b of bytes) raw += ALPHABET[b & 31]
  return format(raw)
}

function format(raw: string): string {
  return `${raw.slice(0, 5)}-${raw.slice(5)}`
}

/**
 * reads a code as a person might type it: any case, with or without the dash or spaces, and with the letters people
 * confuse with digits (O for 0, I and L for 1). Returns the formatted code, or null if it is not one.
 */
export function parseCode(input: string): string | null {
  const raw = input
    .toUpperCase()
    .replace(/[\s-]/g, '')
    .replace(/O/g, '0')
    .replace(/[IL]/g, '1')
  if (raw.length !== CODE_LENGTH || ![...raw].every((c) => ALPHABET.includes(c))) return null
  return format(raw)
}

/** the link that joins a game: the page's address with `#join=CODE.HOSTPREFIX` */
export function joinLink(base: string, code: string, hostKey: string): string {
  const url = new URL(base)
  url.hash = `join=${code}.${hostKey.slice(0, HOST_PREFIX_LENGTH)}`
  return url.toString()
}

/** reads a `#join=...` fragment (the `#` may be included); null if it is not a join link */
export function parseJoinHash(hash: string): { code: string; hostPrefix: string | null } | null {
  const match = /^#?join=([^.]+)(?:\.([0-9a-f]+))?$/i.exec(hash.trim())
  if (!match) return null
  const code = parseCode(match[1])
  if (!code) return null
  const prefix = match[2]?.toLowerCase() ?? null
  return { code, hostPrefix: prefix && prefix.length === HOST_PREFIX_LENGTH ? prefix : null }
}
