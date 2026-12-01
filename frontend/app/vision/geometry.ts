import type { PersonDetection } from '../api/types'

export interface Size {
  width: number
  height: number
}

export interface ProjectedDetection extends PersonDetection {
  left: number
  top: number
  width: number
  height: number
}

// How the image is stretched into the viewport, matching NativeScript's
// Image `stretch` values: 'fill' = aspectFill (cropped), 'fit' = aspectFit (letterboxed).
export type FitMode = 'fill' | 'fit'

export function projectDetections(
  detections: PersonDetection[],
  imageSize: Size,
  viewportSize: Size,
  mode: FitMode = 'fill',
): ProjectedDetection[] {
  if (
    imageSize.width <= 0 ||
    imageSize.height <= 0 ||
    viewportSize.width <= 0 ||
    viewportSize.height <= 0
  ) {
    return []
  }

  const pick = mode === 'fill' ? Math.max : Math.min
  const scale = pick(viewportSize.width / imageSize.width, viewportSize.height / imageSize.height)
  const offsetX = (viewportSize.width - imageSize.width * scale) / 2
  const offsetY = (viewportSize.height - imageSize.height * scale) / 2

  return detections.flatMap((detection) => {
    const left = Math.max(0, detection.x1 * scale + offsetX)
    const top = Math.max(0, detection.y1 * scale + offsetY)
    const right = Math.min(viewportSize.width, detection.x2 * scale + offsetX)
    const bottom = Math.min(viewportSize.height, detection.y2 * scale + offsetY)

    if (right <= left || bottom <= top) {
      return []
    }

    return [{ ...detection, left, top, width: right - left, height: bottom - top }]
  })
}
