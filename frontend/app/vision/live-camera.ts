// The default iOS typings leave these frameworks out.
/// <reference path="../../node_modules/@nativescript/types-ios/lib/ios/objc-x86_64/objc!CoreImage.d.ts" />
/// <reference path="../../node_modules/@nativescript/types-ios/lib/ios/objc-x86_64/objc!CoreMedia.d.ts" />

// iOS live camera built directly on AVFoundation, with no plugin. NativeScript can
// call iOS APIs from JavaScript, so this also runs inside the NativeScript Preview
// app (`ns preview`), which can't load third-party native plugins like camera-plus.
//
// Nothing iOS-specific runs at import time, so importing this file on Android is
// harmless; just don't create a <LiveCamera> there.
import { Utils, View } from '@nativescript/core'

// Longest side of the frames sent to the backend.
const MAX_FRAME_SIDE = 960
const FRAME_TIMEOUT_MS = 5_000

// Enum values are written out because webpack compiles each file on its own and
// can't inline iOS `const enum`s.
const AUTHORIZATION_NOT_DETERMINED = 0 // AVAuthorizationStatus.NotDetermined
const AUTHORIZATION_AUTHORIZED = 3 // AVAuthorizationStatus.Authorized
const ORIENTATION_PORTRAIT = 1 // AVCaptureVideoOrientation.Portrait

export type CameraPermission = 'granted' | 'denied'

// Shows the iOS "allow camera" prompt the first time. After the user has said
// no, iOS never asks again; the only way back is the Settings app.
export function requestCameraPermission(): Promise<CameraPermission> {
  const status = AVCaptureDevice.authorizationStatusForMediaType(AVMediaTypeVideo)
  if (status === AUTHORIZATION_AUTHORIZED) return Promise.resolve('granted')
  if (status !== AUTHORIZATION_NOT_DETERMINED) return Promise.resolve('denied')

  return new Promise((resolve) => {
    AVCaptureDevice.requestAccessForMediaTypeCompletionHandler(AVMediaTypeVideo, (granted) => {
      // iOS calls this on a background queue.
      Utils.dispatchToMainThread(() => resolve(granted ? 'granted' : 'denied'))
    })
  })
}

export function openAppSettings() {
  Utils.openUrl(UIApplicationOpenSettingsURLString)
}

type FrameDelegate = NSObject & { onFrame?: (sampleBuffer: unknown) => void }
let FrameDelegateClass: { new (): FrameDelegate } | undefined

function createFrameDelegate(): FrameDelegate {
  // Defined on first use so this file can be imported on Android.
  FrameDelegateClass ??= (NSObject as any).extend(
    {
      captureOutputDidOutputSampleBufferFromConnection(
        this: FrameDelegate,
        _output: AVCaptureOutput,
        sampleBuffer: unknown,
      ) {
        this.onFrame?.(sampleBuffer)
      },
    },
    { protocols: [AVCaptureVideoDataOutputSampleBufferDelegate] },
  )
  return new FrameDelegateClass!()
}

export class LiveCamera extends View {
  static errorEvent = 'errorEvent'

  private session: AVCaptureSession | null = null
  private previewLayer: AVCaptureVideoPreviewLayer | null = null
  private output: AVCaptureVideoDataOutput | null = null
  private delegate: FrameDelegate | null = null
  private callbackQueue: NSObject & OS_dispatch_queue = null!
  private ciContext: CIContext | null = null
  private colorSpace: unknown = null
  private pendingFrame: ((sampleBuffer: unknown) => void) | null = null

  createNativeView() {
    return UIView.new()
  }

  initNativeView() {
    super.initNativeView()
    try {
      this.startSession()
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      // Let the page attach its listeners before reporting.
      setTimeout(() => this.notify({ eventName: LiveCamera.errorEvent, object: this, message }))
    }
  }

  disposeNativeView() {
    this.pendingFrame = null
    this.output?.setSampleBufferDelegateQueue(null!, null!)
    this.session?.stopRunning()
    this.previewLayer?.removeFromSuperlayer()
    this.session = null
    this.previewLayer = null
    this.output = null
    this.delegate = null
    super.disposeNativeView()
  }

  onLayout(left: number, top: number, right: number, bottom: number) {
    super.onLayout(left, top, right, bottom)
    if (this.previewLayer) {
      this.previewLayer.frame = CGRectMake(
        0,
        0,
        Utils.layout.toDeviceIndependentPixels(right - left),
        Utils.layout.toDeviceIndependentPixels(bottom - top),
      )
    }
  }

  // Grabs the next frame from the running preview as a base64 JPEG. No shutter
  // sound, unlike taking a photo.
  captureJpegBase64(): Promise<string> {
    const output = this.output
    const delegate = this.delegate
    if (!output || !delegate) return Promise.reject(new Error('The camera is not running.'))
    if (this.pendingFrame) return Promise.reject(new Error('A frame is already being captured.'))

    return new Promise((resolve, reject) => {
      const finish = () => {
        clearTimeout(timer)
        this.pendingFrame = null
        // Only listen for frames while one is wanted, so idle frames cost nothing.
        output.setSampleBufferDelegateQueue(null!, null!)
      }
      const timer = setTimeout(() => {
        finish()
        reject(new Error('The camera did not deliver a frame.'))
      }, FRAME_TIMEOUT_MS)

      this.pendingFrame = (sampleBuffer) => {
        finish()
        try {
          resolve(this.encodeFrame(sampleBuffer))
        } catch (error) {
          reject(error)
        }
      }
      output.setSampleBufferDelegateQueue(delegate, this.callbackQueue)
    })
  }

  private startSession() {
    const device = AVCaptureDevice.defaultDeviceWithMediaType(AVMediaTypeVideo)
    if (!device) throw new Error('No camera was found on this device.')
    // Throws if the camera can't be opened (e.g. in use by another app).
    const input = AVCaptureDeviceInput.deviceInputWithDeviceError(device)

    const session = AVCaptureSession.new()
    session.sessionPreset = AVCaptureSessionPreset1280x720
    if (!session.canAddInput(input)) throw new Error('The camera could not be opened.')
    session.addInput(input)

    const output = AVCaptureVideoDataOutput.new()
    output.alwaysDiscardsLateVideoFrames = true
    if (!session.canAddOutput(output)) throw new Error('The camera could not be opened.')
    session.addOutput(output)
    // Deliver frames upright, so box coordinates match what's on screen.
    const connection = output.connectionWithMediaType(AVMediaTypeVideo)
    if (connection?.supportsVideoOrientation) connection.videoOrientation = ORIENTATION_PORTRAIT

    const previewLayer = AVCaptureVideoPreviewLayer.layerWithSession(session)
    // Matches the 'fill' projection the Vision screen uses for camera boxes.
    previewLayer.videoGravity = AVLayerVideoGravityResizeAspectFill
    this.nativeViewProtected.layer.addSublayer(previewLayer)

    const delegate = createFrameDelegate()
    delegate.onFrame = (sampleBuffer) => this.pendingFrame?.(sampleBuffer)

    this.session = session
    this.output = output
    this.previewLayer = previewLayer
    this.delegate = delegate
    // Called from the UI thread, so this is the main queue: frames are handled
    // on the same thread as the rest of the app's JavaScript.
    this.callbackQueue = dispatch_get_current_queue()
    this.ciContext = CIContext.new()
    this.colorSpace = CGColorSpaceCreateDeviceRGB()

    session.startRunning()
  }

  private encodeFrame(sampleBuffer: unknown): string {
    let image = CIImage.imageWithCVPixelBuffer(CMSampleBufferGetImageBuffer(sampleBuffer))
    const { width, height } = image.extent.size
    const scale = Math.min(1, MAX_FRAME_SIDE / Math.max(width, height))
    if (scale < 1) image = image.imageByApplyingTransform(CGAffineTransformMakeScale(scale, scale))

    const jpeg = this.ciContext!.JPEGRepresentationOfImageColorSpaceOptions(
      image,
      this.colorSpace,
      NSDictionary.new(),
    )
    if (!jpeg) throw new Error('The camera frame could not be encoded.')
    // 0 = no line breaks (an empty NSDataBase64EncodingOptions).
    return jpeg.base64EncodedStringWithOptions(0 as NSDataBase64EncodingOptions)
  }
}
