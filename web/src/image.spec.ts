import { describe, expect, it } from 'vitest'
import { boxStyle, fitWithin, jpegDataUrl } from './image'

describe('fitWithin', () => {
  it('scales the longest side down to the limit', () => {
    expect(fitWithin({ width: 4032, height: 3024 }, 1440)).toEqual({ width: 1440, height: 1080 })
    expect(fitWithin({ width: 3024, height: 4032 }, 640)).toEqual({ width: 480, height: 640 })
  })

  it('never scales up', () => {
    expect(fitWithin({ width: 300, height: 200 }, 1440)).toEqual({ width: 300, height: 200 })
  })
})

describe('boxStyle', () => {
  const box = { confidence: 0.9, x1: 100, y1: 50, x2: 300, y2: 250 }

  it('positions a box in percent of the image', () => {
    expect(boxStyle(box, { width: 400, height: 500 })).toEqual({
      left: '25%',
      top: '10%',
      width: '50%',
      height: '40%',
    })
  })

  it('keeps boxes inside the image', () => {
    const style = boxStyle({ ...box, x1: -20, x2: 500 }, { width: 400, height: 500 })
    expect(style.left).toBe('0%')
    expect(style.width).toBe('100%')
  })

  it('hides boxes when the image size is unknown', () => {
    expect(boxStyle(box, { width: 0, height: 0 })).toEqual({ display: 'none' })
  })
})

it('builds a JPEG data URL', () => {
  expect(jpegDataUrl('abc')).toBe('data:image/jpeg;base64,abc')
})
