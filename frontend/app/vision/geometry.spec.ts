import { describe, expect, it } from 'vitest'
import { projectDetections } from './geometry'

const person = {
  confidence: 0.9,
  x1: 100,
  y1: 100,
  x2: 200,
  y2: 200,
}

describe('projectDetections', () => {
  it('maps image-space boxes into an aspect-fill viewport', () => {
    const [box] = projectDetections([person], { width: 640, height: 480 }, { width: 320, height: 320 })

    expect(box.left).toBeCloseTo(13.33, 2)
    expect(box.top).toBeCloseTo(66.67, 2)
    expect(box.width).toBeCloseTo(66.67, 2)
    expect(box.height).toBeCloseTo(66.67, 2)
  })

  it('maps image-space boxes into an aspect-fit (letterboxed) viewport', () => {
    const [box] = projectDetections(
      [person],
      { width: 640, height: 480 },
      { width: 320, height: 320 },
      'fit',
    )

    expect(box.left).toBeCloseTo(50, 2)
    expect(box.top).toBeCloseTo(90, 2)
    expect(box.width).toBeCloseTo(50, 2)
    expect(box.height).toBeCloseTo(50, 2)
  })

  it('clips boxes to the visible viewport', () => {
    const [box] = projectDetections(
      [{ ...person, x1: 0, x2: 200 }],
      { width: 640, height: 480 },
      { width: 320, height: 320 },
    )

    expect(box.left).toBe(0)
    expect(box.width).toBeCloseTo(80, 2)
  })

  it('returns no boxes when dimensions are unavailable', () => {
    expect(projectDetections([person], { width: 0, height: 480 }, { width: 320, height: 320 })).toEqual([])
  })
})
