import { describe, expect, it } from 'vitest'
import { ALPHABET, joinLink, newCode, parseCode, parseJoinHash } from './code'
import { open, roomKey, roomTag, seal } from './secure'

describe('join codes', () => {
  it('are two groups of five characters from the alphabet, and differ', () => {
    const codes = new Set(Array.from({ length: 200 }, () => newCode()))
    expect(codes.size).toBe(200)
    for (const code of codes) {
      expect(code).toMatch(/^[0-9A-Z]{5}-[0-9A-Z]{5}$/)
      expect([...code.replace('-', '')].every((c) => ALPHABET.includes(c))).toBe(true)
    }
  })

  it('read back however a person types them', () => {
    expect(parseCode('k7m2q-x9pda')).toBe('K7M2Q-X9PDA')
    expect(parseCode(' K7M2Q X9PDA ')).toBe('K7M2Q-X9PDA')
    expect(parseCode('K7M2QX9PDA')).toBe('K7M2Q-X9PDA')
    // letters people mistake for digits
    expect(parseCode('OOOOO-IIIII')).toBe('00000-11111')
    expect(parseCode('LLLLL-00000')).toBe('11111-00000')
  })

  it('reject anything else', () => {
    expect(parseCode('K7M2Q-X9PD')).toBeNull() // too short
    expect(parseCode('K7M2Q-X9PDAA')).toBeNull() // too long
    expect(parseCode('K7M2Q-X9PDU')).toBeNull() // U is not in the alphabet
    expect(parseCode('')).toBeNull()
  })

  it('travel in a link with the start of the host key, after the #', () => {
    const key = 'ab'.repeat(32)
    const link = joinLink('https://uttt.example/play?x=1#old', 'K7M2Q-X9PDA', key)
    expect(link).toBe('https://uttt.example/play?x=1#join=K7M2Q-X9PDA.abababababababab')
    const hash = new URL(link).hash
    expect(parseJoinHash(hash)).toEqual({ code: 'K7M2Q-X9PDA', hostPrefix: 'abababababababab' })
    expect(parseJoinHash('#join=k7m2qx9pda')).toEqual({ code: 'K7M2Q-X9PDA', hostPrefix: null })
    expect(parseJoinHash('#something')).toBeNull()
    expect(parseJoinHash('#join=nonsense')).toBeNull()
  })
})

describe('room tag and encryption', () => {
  it('come from the code: the same for both players, different for another code', async () => {
    expect(await roomTag('K7M2Q-X9PDA')).toBe(await roomTag('K7M2Q-X9PDA'))
    expect(await roomTag('K7M2Q-X9PDA')).not.toBe(await roomTag('K7M2Q-X9PDB'))
    expect(await roomTag('K7M2Q-X9PDA')).toMatch(/^[0-9a-f]{32}$/)
  })

  it('a sealed message opens with the same code only, and not once tampered with', async () => {
    const key = await roomKey('K7M2Q-X9PDA')
    const message = { t: 'chat', text: 'héllo 👋', n: [1, 2, 3] }
    const sealed = await seal(key, message)
    expect(sealed).not.toContain('chat')
    expect(await open(key, sealed)).toEqual(message)
    expect(await open(await roomKey('K7M2Q-X9PDB'), sealed)).toBeNull()
    const tampered = sealed.slice(0, -4) + (sealed.endsWith('AAAA') ? 'BBBB' : 'AAAA')
    expect(await open(key, tampered)).toBeNull()
    expect(await open(key, 'not base64 at all!')).toBeNull()
    // the same message sealed twice looks different (a fresh IV each time)
    expect(await seal(key, message)).not.toBe(sealed)
  })
})
