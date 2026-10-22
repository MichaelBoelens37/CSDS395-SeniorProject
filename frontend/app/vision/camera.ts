// Device-only code (imports @nativescript/core), so it is checked by running
// the app, not by Vitest. Keep logic worth unit-testing in overlay.ts.
import { ImageSource } from '@nativescript/core'
import { isAvailable, requestCameraPermissions, takePicture } from '@nativescript/camera'

export class CameraError extends Error {
  readonly reason: 'unavailable' | 'permission'

  constructor(reason: 'unavailable' | 'permission', message: string) {
    super(message)
    this.name = 'CameraError'
    this.reason = reason
  }
}

export interface CapturedPhoto {
  image: ImageSource
  /** JPEG, base64-encoded, ready for POST /api/detect. */
  base64: string
}

// Longest side of the uploaded photo, in pixels. YOLO resizes to 640 px
// internally, so larger photos only make uploads slower.
const UPLOAD_MAX_SIZE = 1280
const JPEG_QUALITY = 80

/**
 * Opens the camera app and returns the photo, or null if the user backs out.
 * Throws CameraError if there is no camera or permission is refused.
 */
export async function capturePhoto(): Promise<CapturedPhoto | null> {
  if (!isAvailable()) {
    // e.g. the iOS simulator, which has no camera.
    throw new CameraError('unavailable', 'No camera is available on this device.')
  }

  const permission = await requestCameraPermissions()
  if (!permission.Success) {
    throw new CameraError('permission', 'Camera permission was denied. Turn it on in Settings.')
  }

  let asset
  try {
    asset = await takePicture({ saveToGallery: false })
  } catch (error) {
    if (error instanceof Error && error.message === 'cancelled') return null
    throw error
  }

  // On Android the plugin rotates the file to match the EXIF orientation, so
  // the decoded image is upright and box coordinates line up with what's shown.
  const original = await ImageSource.fromAsset(asset)
  const image =
    Math.max(original.width, original.height) > UPLOAD_MAX_SIZE
      ? await original.resizeAsync(UPLOAD_MAX_SIZE)
      : original
  const base64 = await image.toBase64StringAsync('jpg', JPEG_QUALITY)

  return { image, base64 }
}
