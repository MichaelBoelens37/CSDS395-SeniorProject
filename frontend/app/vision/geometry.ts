import type { Detection } from '../api/types'

export interface Size {
  width: number
  height: number
}

export interface ProjectedDetection extends Detection {
  left: number
  top: number
  width: number
  height: number
}

export function projectDetections(
  detections: Detection[],
  imageSize: Size,
  viewportSize: Size,
): ProjectedDetection[] {
  if (
    imageSize.width <= 0 ||
    imageSize.height <= 0 ||
    viewportSize.width <= 0 ||
    viewportSize.height <= 0
  ) {
    return []
  }

  const scale = Math.max(
    viewportSize.width / imageSize.width,
    viewportSize.height / imageSize.height,
  )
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
