// Turning photos and camera frames into the base64 JPEGs the backend expects.
import type { PersonDetection } from '@app/api/types'

export interface Size {
  width: number
  height: number
}

export interface EncodedImage extends Size {
  // "data:image/jpeg;base64,..." for <img src>.
  dataUrl: string
  // The same JPEG without the data: prefix, for the API.
  base64: string
}

// Scale (width, height) down so its longest side is at most maxSide. Never scales up.
export function fitWithin(size: Size, maxSide: number): Size {
  const scale = Math.min(1, maxSide / Math.max(size.width, size.height))
  return {
    width: Math.max(1, Math.round(size.width * scale)),
    height: Math.max(1, Math.round(size.height * scale)),
  }
}

// CSS position of a box, in % of the image it was found in. The overlay sits on a
// wrapper exactly the size of the displayed image, so this works at any zoom.
export function boxStyle(box: PersonDetection, image: Size): Record<string, string> {
  if (image.width <= 0 || image.height <= 0) return { display: 'none' }
  const clamp = (value: number, total: number) => Math.min(Math.max(value, 0), total)
  const left = clamp(box.x1, image.width)
  const top = clamp(box.y1, image.height)
  const right = clamp(box.x2, image.width)
  const bottom = clamp(box.y2, image.height)
  const pct = (value: number, total: number) => `${(value / total) * 100}%`
  return {
    left: pct(left, image.width),
    top: pct(top, image.height),
    width: pct(Math.max(0, right - left), image.width),
    height: pct(Math.max(0, bottom - top), image.height),
  }
}

export function jpegDataUrl(base64: string): string {
  return `data:image/jpeg;base64,${base64}`
}

function encode(source: CanvasImageSource, size: Size, maxSide: number, quality: number): EncodedImage {
  const { width, height } = fitWithin(size, maxSide)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('This browser cannot process images (no canvas support).')
  context.drawImage(source, 0, 0, width, height)
  const dataUrl = canvas.toDataURL('image/jpeg', quality)
  return { dataUrl, base64: dataUrl.slice(dataUrl.indexOf(',') + 1), width, height }
}

// A picked file (JPEG, PNG, HEIC on iPhone Safari, ...) as a resized JPEG. Browsers
// apply the photo's EXIF rotation when decoding, so the result is upright.
export async function fileToJpeg(file: File, maxSide: number, quality = 0.85): Promise<EncodedImage> {
  const url = URL.createObjectURL(file)
  try {
    const image = new Image()
    image.src = url
    try {
      await image.decode()
    } catch {
      throw new Error("That file couldn't be opened as an image. Try a JPEG or PNG photo.")
    }
    return encode(image, { width: image.naturalWidth, height: image.naturalHeight }, maxSide, quality)
  } finally {
    URL.revokeObjectURL(url)
  }
}

// The current frame of a playing <video> (the live camera) as a resized JPEG.
export function videoFrameToJpeg(video: HTMLVideoElement, maxSide: number, quality = 0.7): EncodedImage {
  if (!video.videoWidth || !video.videoHeight) throw new Error('The camera has no picture yet.')
  return encode(video, { width: video.videoWidth, height: video.videoHeight }, maxSide, quality)
}
