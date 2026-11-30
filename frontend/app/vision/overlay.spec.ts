import { describe, expect, it } from 'vitest'
import { ApiError } from '../api/client'
import {
  describeDetectError,
  formatConfidence,
  makeSessionId,
  mapBoxesToView,
  summarizeDetections,
} from './overlay'

const box = (x1: number, y1: number, x2: number, y2: number, confidence = 0.9) => ({
  confidence,
  x1,
  y1,
  x2,
  y2,
})

describe('mapBoxesToView', () => {
  it('scales boxes when the photo and view have the same shape', () => {
    // 1000x2000 photo shown in a 100x200 view: everything scales by 0.1.
    const [b] = mapBoxesToView([box(100, 200, 500, 1200)], { width: 1000, height: 2000 }, { width: 100, height: 200 }, 'aspectFill')
    expect(b).toMatchObject({ left: 10, top: 20, width: 40, height: 100 })
  })

  it('accounts for the sides cropped off by aspectFill', () => {
    // 400x300 photo in a 300x300 view: scale = 1, 50px cropped off each side.
    const [b] = mapBoxesToView([box(100, 0, 200, 300)], { width: 400, height: 300 }, { width: 300, height: 300 }, 'aspectFill')
    expect(b).toMatchObject({ left: 50, top: 0, width: 100, height: 300 })
  })

  it('accounts for the bars added by aspectFit', () => {
    // 400x200 photo in a 200x200 view: scale = 0.5, 50px bars above and below.
    const [b] = mapBoxesToView([box(0, 0, 400, 200)], { width: 400, height: 200 }, { width: 200, height: 200 }, 'aspectFit')
    expect(b).toMatchObject({ left: 0, top: 50, width: 200, height: 100 })
  })

  it('clips a box that runs into the cropped area', () => {
    const [b] = mapBoxesToView([box(0, 0, 100, 300)], { width: 400, height: 300 }, { width: 300, height: 300 }, 'aspectFill')
    // x 0..100 maps to -50..50, so only 0..50 is visible.
    expect(b).toMatchObject({ left: 0, width: 50 })
  })

  it('drops a box that is entirely in the cropped area', () => {
    const boxes = mapBoxesToView([box(0, 0, 40, 300)], { width: 400, height: 300 }, { width: 300, height: 300 }, 'aspectFill')
    expect(boxes).toEqual([])
  })

  it('returns nothing before the view has been measured', () => {
    expect(mapBoxesToView([box(0, 0, 10, 10)], { width: 100, height: 100 }, { width: 0, height: 0 }, 'aspectFill')).toEqual([])
  })

  it('labels each box with its confidence', () => {
    const [b] = mapBoxesToView([box(0, 0, 10, 10, 0.876)], { width: 10, height: 10 }, { width: 10, height: 10 }, 'aspectFill')
    expect(b.label).toBe('PERSON 0.88')
  })
})

describe('text helpers', () => {
  it('formats confidence with two decimals', () => {
    expect(formatConfidence(0.5)).toBe('0.50')
  })

  it('summarizes the count', () => {
    expect(summarizeDetections(0)).toBe('No person detected')
    expect(summarizeDetections(1)).toBe('1 person detected')
    expect(summarizeDetections(3)).toBe('3 people detected')
  })

  it('makes a session id the backend accepts', () => {
    const id = makeSessionId(new Date(2026, 9, 20, 8, 5, 9), () => 0.5)
    expect(id).toMatch(/^20261020-080509-[0-9a-z]{4}$/)
    expect(id).toMatch(/^[A-Za-z0-9_-]{1,64}$/) // backend's session_id rule
  })

  it('explains server and network errors', () => {
    expect(describeDetectError(new ApiError(503, ''), 'http://x')).toContain('model')
    expect(describeDetectError(new ApiError(422, ''), 'http://x')).toContain('could not read')
    expect(describeDetectError(new TypeError('Network request failed'), 'http://10.0.2.2:8000')).toBe(
      "Can't reach the backend at http://10.0.2.2:8000.",
    )
  })
})
