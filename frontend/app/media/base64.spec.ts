import { describe, expect, it } from 'vitest'
import { encodeBase64 } from './base64'

describe('encodeBase64', () => {
  it('encodes bytes and adds padding when needed', () => {
    expect(encodeBase64(new Uint8Array([102, 111, 111]))).toBe('Zm9v')
    expect(encodeBase64(new Uint8Array([102]))).toBe('Zg==')
    expect(encodeBase64(new Uint8Array([102, 111]))).toBe('Zm8=')
  })

  it('keeps base64 chunks aligned across large inputs', () => {
    const bytes = new Uint8Array(12_290).fill(255)
    expect(encodeBase64(bytes)).toBe(Buffer.from(bytes).toString('base64'))
  })
})
