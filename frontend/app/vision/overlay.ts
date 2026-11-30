// Pure TypeScript: no @nativescript/core imports, so it can be unit-tested in Node.
import { ApiError } from '../api/client'
import type { PersonDetection } from '../api/types'

/** The two NativeScript Image `stretch` modes the overlay supports. */
export type Stretch = 'aspectFill' | 'aspectFit'

export interface Size {
  width: number
  height: number
}

/** A box positioned in the view's coordinate space (DIPs), ready to draw. */
export interface OverlayBox {
  left: number
  top: number
  width: number
  height: number
  confidence: number
  label: string
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max)

/**
 * Converts box coordinates from photo pixels to positions on screen.
 *
 * The photo is drawn scaled (and, with aspectFill, cropped) to fit the view,
 * so each coordinate is scaled by the same factor as the photo and shifted by
 * the same offset. Boxes are clipped to the view; boxes entirely in the
 * cropped-away area are dropped.
 */
export function mapBoxesToView(
  detections: PersonDetection[],
  image: Size,
  view: Size,
  stretch: Stretch,
): OverlayBox[] {
  if (image.width <= 0 || image.height <= 0 || view.width <= 0 || view.height <= 0) {
    return []
  }

  const fitScales = [view.width / image.width, view.height / image.height]
  const scale = stretch === 'aspectFill' ? Math.max(...fitScales) : Math.min(...fitScales)
  const offsetX = (view.width - image.width * scale) / 2
  const offsetY = (view.height - image.height * scale) / 2

  const boxes: OverlayBox[] = []
  for (const d of detections) {
    const left = clamp(offsetX + d.x1 * scale, 0, view.width)
    const right = clamp(offsetX + d.x2 * scale, 0, view.width)
    const top = clamp(offsetY + d.y1 * scale, 0, view.height)
    const bottom = clamp(offsetY + d.y2 * scale, 0, view.height)
    if (right - left < 1 || bottom - top < 1) continue

    boxes.push({
      left,
      top,
      width: right - left,
      height: bottom - top,
      confidence: d.confidence,
      label: `PERSON ${formatConfidence(d.confidence)}`,
    })
  }
  return boxes
}

/** Two decimals, matching the "Person: 0.87" labels in personDetect/ scripts. */
export function formatConfidence(confidence: number): string {
  return confidence.toFixed(2)
}

export function summarizeDetections(count: number): string {
  if (count === 0) return 'No person detected'
  if (count === 1) return '1 person detected'
  return `${count} people detected`
}

/**
 * Readable, sortable id for one app launch, e.g. "20261020-203912-k3f9".
 * Uses local time; the random suffix keeps two phones started in the same
 * second apart.
 */
export function makeSessionId(now: Date, random: () => number = Math.random): string {
  const pad = (n: number) => String(n).padStart(2, '0')
  const date = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}`
  const time = `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
  const suffix = Math.floor(random() * 36 ** 4)
    .toString(36)
    .padStart(4, '0')
  return `${date}-${time}-${suffix}`
}

/** Turns a failed detect request into a message for the footer. */
export function describeDetectError(error: unknown, baseUrl: string): string {
  if (error instanceof ApiError) {
    switch (error.status) {
      case 503:
        return 'The server could not load the detection model. Check the backend terminal.'
      case 413:
        return 'That photo is too large for the server.'
      case 422:
        return 'The server could not read that photo.'
      default:
        return `The server returned an error (${error.status}).`
    }
  }
  return `Can't reach the backend at ${baseUrl}.`
}
