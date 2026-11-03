<template>
  <GridLayout rows="auto, *">
    <AppHeader row="0" title="Vision" />

    <ScrollView row="1">
      <StackLayout class="screen-content">
        <GridLayout columns="*, auto" class="vision-title-row">
          <StackLayout col="0">
            <Label text="FACE + PERSON DETECTION" class="eyebrow" />
            <Label text="Live vision" class="screen-title" />
          </StackLayout>

          <Label
            col="1"
            :text="inputMode === 'camera' ? (isLive ? '●  LIVE' : '●  PAUSED') : '●  UPLOAD'"
            class="status-pill"
            verticalAlignment="bottom"
          />
        </GridLayout>

        <Label text="Face + person" class="mode-pill" />

        <GridLayout columns="*, *" class="input-mode-switch">
          <Button
            col="0"
            text="Upload media"
            :isEnabled="!isProcessing"
            :class="inputMode === 'upload' ? 'mode-button mode-button-active' : 'mode-button'"
            @tap="inputMode = 'upload'"
          />
          <Button
            col="1"
            text="Live camera"
            :isEnabled="!isProcessing"
            :class="inputMode === 'camera' ? 'mode-button mode-button-active' : 'mode-button'"
            @tap="enableCamera"
          />
        </GridLayout>

        <GridLayout columns="*, auto" class="upload-actions">
          <Button
            col="0"
            text="Choose photo or video"
            class="primary-button"
            :isEnabled="!isProcessing"
            @tap="chooseMedia"
          />
          <Button
            v-if="selectedMediaPath"
            col="1"
            text="Clear"
            class="secondary-button"
            @tap="clearMedia"
          />
        </GridLayout>

        <GridLayout rows="*, auto" class="camera-card">
          <GridLayout
            row="0"
            rows="auto, *, auto"
            class="camera-stage"
            @layoutChanged="updateStageSize"
          >
            <CameraPlus
              v-if="inputMode === 'camera' && active && permissionState === 'granted'"
              rowSpan="3"
              width="100%"
              height="100%"
              class="camera-preview"
              :confirmPhotos="false"
              :saveToGallery="false"
              :showCaptureIcon="false"
              :showFlashIcon="false"
              :showGalleryIcon="false"
              :showToggleIcon="false"
              @loaded="onCameraLoaded"
              @unloaded="onCameraUnloaded"
              @errorEvent="onCameraError"
            />

            <Image
              v-else-if="inputMode === 'upload' && selectedMediaType === 'image' && selectedImage"
              rowSpan="3"
              :src="selectedImage"
              stretch="aspectFill"
              class="uploaded-image"
            />

            <GridLayout
              v-else-if="inputMode === 'upload' && selectedMediaType === 'video'"
              rowSpan="3"
              class="video-result-panel"
            >
              <StackLayout horizontalAlignment="center" verticalAlignment="center">
                <Label text="VIDEO ANALYSIS" class="video-eyebrow" />
                <Label :text="selectedMediaName" class="video-name" textWrap="true" />
                <Label
                  v-if="isProcessing"
                  text="Analyzing up to five frames…"
                  class="camera-message"
                  textWrap="true"
                />
                <Label
                  v-else-if="videoFrames.length"
                  :text="videoSummary"
                  class="camera-message"
                  textWrap="true"
                />
              </StackLayout>
            </GridLayout>

            <GridLayout
              v-else-if="inputMode === 'upload'"
              rowSpan="3"
              class="video-result-panel"
            >
              <StackLayout horizontalAlignment="center" verticalAlignment="center">
                <Label text="Select a photo or video" class="camera-message" textWrap="true" />
                <Label
                  text="Photos are analyzed as one image. Videos are sampled at up to five timestamps."
                  class="camera-message"
                  textWrap="true"
                />
                <Label text="Images and videos: up to 20 MB · Videos: MP4, MOV, M4V, or 3GP, up to 2 minutes" class="video-hint" textWrap="true" />
              </StackLayout>
            </GridLayout>

            <AbsoluteLayout
              v-if="inputMode === 'camera' || selectedMediaType === 'image'"
              rowSpan="3"
              class="detection-layer"
            >
              <GridLayout
                v-for="(box, index) in projectedDetections"
                :key="`${box.label}-${index}`"
                :left="box.left"
                :top="box.top"
                :width="box.width"
                :height="box.height"
                :class="
                  box.label === 'face'
                    ? 'detection-frame face-frame'
                    : 'detection-frame person-detection-frame'
                "
              >
                <Label
                  :text="`${box.label.toUpperCase()} ${box.confidence.toFixed(2)}`"
                  class="detection-tag"
                  verticalAlignment="top"
                  horizontalAlignment="left"
                />
              </GridLayout>
            </AbsoluteLayout>

            <GridLayout
              v-if="inputMode === 'camera' || selectedMediaType === 'image'"
              rowSpan="3"
              rows="auto, *, auto"
              class="camera-overlay"
            >
              <Label
                row="0"
                :text="inputMode === 'camera' ? `${isLive ? 'LIVE' : 'PAUSED'} · ${lastFrameTime || 'Waiting for frame'}` : 'UPLOADED IMAGE'"
                class="camera-timestamp"
              />

              <GridLayout
                v-if="captured"
                rowSpan="3"
                class="snapshot-overlay"
              >
                <Label
                  text="✓  Frame analyzed"
                  class="snapshot-toast"
                  horizontalAlignment="center"
                  verticalAlignment="center"
                />
              </GridLayout>

              <GridLayout
                v-if="inputMode === 'camera'"
                row="2"
                columns="auto, auto"
                class="camera-controls"
                horizontalAlignment="center"
              >
                <Button
                  col="0"
                  :text="isLive ? 'Ⅱ' : '▶'"
                  class="camera-control"
                  @tap="isLive = !isLive"
                />
                <Button
                  col="1"
                  text="●"
                  class="camera-control camera-control-primary"
                  :isEnabled="permissionState === 'granted' && !isProcessing"
                  @tap="takeSnapshot"
                />
              </GridLayout>
            </GridLayout>

            <GridLayout
              v-if="inputMode === 'camera' && permissionState !== 'granted'"
              rowSpan="3"
              class="permission-panel"
            >
              <StackLayout
                horizontalAlignment="center"
                verticalAlignment="center"
                class="permission-content"
              >
                <Label
                  :text="permissionMessage"
                  class="camera-message"
                  textWrap="true"
                  horizontalAlignment="center"
                />
                <Button
                  v-if="permissionState === 'denied' || permissionState === 'error'"
                  text="Allow camera"
                  class="primary-button"
                  @tap="requestCameraAccess"
                />
              </StackLayout>
            </GridLayout>

            <GridLayout
              v-if="detectionError"
              row="1"
              class="detection-error"
              verticalAlignment="top"
            >
              <Label :text="detectionError" class="camera-message" textWrap="true" />
              <Button
                v-if="inputMode === 'camera' || selectedMediaPath"
                :text="inputMode === 'upload' ? 'Retry upload' : 'Retry detection'"
                class="primary-button"
                :isEnabled="!isProcessing"
                @tap="retryCurrentDetection"
              />
            </GridLayout>
          </GridLayout>

          <GridLayout row="1" columns="*, auto" class="camera-footer">
            <Label col="0" :text="footerText" class="camera-footer-text" />
            <Label col="1" :text="latencyText" class="camera-footer-accent" />
          </GridLayout>
        </GridLayout>
      </StackLayout>
    </ScrollView>
  </GridLayout>
</template>

<script setup lang="ts">
import { check, request } from '@nativescript-community/perms'
import { File, ImageSource, getFileAccess } from '@nativescript/core'
import type { EventData, ImageAsset, View } from '@nativescript/core'
import { openFilePicker } from '@nativescript-community/ui-document-picker'
import {
  CameraPlus,
  type ErrorEvent,
  type PhotoCapturedEvent,
} from '@nstudio/nativescript-camera-plus'
import { computed, onMounted, ref, shallowRef, watch } from 'nativescript-vue'
import AppHeader from '../components/AppHeader.vue'
import { ApiError, api } from '../api'
import type { Detection, VideoFrameDetection } from '../api/types'
import { encodeBase64 } from '../media/base64'
import { projectDetections } from '../vision/geometry'

const props = defineProps<{ active: boolean }>()
type PermissionState = 'checking' | 'granted' | 'denied' | 'error'
type InputMode = 'upload' | 'camera'

const permissionState = ref<PermissionState>('checking')
const permissionMessage = ref('Choose Live camera to request camera access.')
const inputMode = ref<InputMode>('upload')
const isLive = ref(true)
const isProcessing = ref(false)
const captured = ref(false)
const detectionError = ref('')
const detections = ref<Detection[]>([])
const selectedMediaPath = ref('')
const selectedMediaName = ref('')
const selectedMediaType = ref<'image' | 'video' | ''>('')
const selectedImage = shallowRef<ImageSource | null>(null)
const videoFrames = ref<VideoFrameDetection[]>([])
const frameSize = ref({ width: 0, height: 0 })
const stageSize = ref({ width: 0, height: 0 })
const latencyMs = ref<number | null>(null)
const lastFrameTime = ref('')

const cameraView = shallowRef<CameraPlus | null>(null)
const cameraReady = ref(false)
const shouldDetect = computed(
  () =>
    inputMode.value === 'camera' &&
    props.active &&
    isLive.value &&
    cameraReady.value &&
    !detectionError.value,
)
const projectedDetections = computed(() =>
  projectDetections(detections.value, frameSize.value, stageSize.value),
)
const faceCount = computed(() => detections.value.filter((item) => item.label === 'face').length)
const personCount = computed(() => detections.value.filter((item) => item.label === 'person').length)
const footerText = computed(() => {
  if (!props.active) return 'Camera stopped'
  if (inputMode.value === 'upload') {
    if (isProcessing.value) return 'Analyzing uploaded media…'
    if (selectedMediaType.value === 'video' && videoFrames.value.length) {
      return `${videoFrames.value.length} video frames analyzed`
    }
    if (selectedMediaType.value === 'image' && selectedMediaPath.value) {
      return `${faceCount.value} faces · ${personCount.value} people`
    }
    return 'Choose a photo or video to analyze'
  }
  if (!cameraReady.value) return 'Starting camera…'
  if (!isLive.value) return 'Detection paused'
  return `${faceCount.value} faces · ${personCount.value} people`
})
const latencyText = computed(() =>
  inputMode.value === 'upload' && selectedMediaType.value === 'video' && latencyMs.value !== null
    ? `${latencyMs.value}ms total`
    : latencyMs.value === null
      ? 'Waiting for detection'
      : `${latencyMs.value}ms · CPU`,
)
const videoSummary = computed(() => {
  const faces = videoFrames.value.reduce(
    (total, frame) => total + frame.detections.filter((item) => item.label === 'face').length,
    0,
  )
  const people = videoFrames.value.reduce(
    (total, frame) => total + frame.detections.filter((item) => item.label === 'person').length,
    0,
  )
  return `${videoFrames.value.length} frames sampled · ${faces} face detections · ${people} person detections`
})

let pollTimer: ReturnType<typeof setTimeout> | undefined
let snapshotTimer: ReturnType<typeof setTimeout> | undefined
let detectionGeneration = 0
let cancelPendingCapture: (() => void) | undefined
const MAX_UPLOAD_IMAGE_BYTES = 20_000_000
const MAX_UPLOAD_VIDEO_BYTES = 20_000_000

function errorText(error: unknown): string {
  if (error instanceof ApiError) return error.message
  return error instanceof Error ? error.message : 'An unexpected camera or detection error occurred.'
}

function mediaExtension(path: string): string {
  const name = path.split(/[\\/]/).pop()?.split(/[?#]/)[0] ?? ''
  return name.match(/\.([a-z0-9]+)$/i)?.[1]?.toLowerCase() ?? ''
}

function mediaName(path: string): string {
  const rawName = path.split(/[\\/]/).pop()?.split(/[?#]/)[0] ?? ''
  try {
    return decodeURIComponent(rawName) || 'Selected media'
  } catch {
    return rawName || 'Selected media'
  }
}

function decodedPath(path: string): string {
  try {
    return decodeURI(path)
  } catch {
    return path
  }
}

async function chooseMedia() {
  inputMode.value = 'upload'
  detectionError.value = ''

  try {
    const selection = await openFilePicker({
      extensions: ['jpg', 'jpeg', 'png', 'webp', 'heic', 'mp4', 'mov', 'm4v', '3gp'],
      multipleSelection: false,
    })
    const selectedPath = selection.files[0]
    if (!selectedPath) return
    const pickedFile = File.fromPath(decodedPath(selectedPath), true)
    const path = pickedFile.path

    const extension = mediaExtension(pickedFile.name) || mediaExtension(path)
    const imageExtensions = ['jpg', 'jpeg', 'png', 'webp', 'heic']
    const videoExtensions = ['mp4', 'mov', 'm4v', '3gp']
    if (!imageExtensions.includes(extension) && !videoExtensions.includes(extension)) {
      throw new Error('Choose a JPG, PNG, WEBP, HEIC, MP4, MOV, M4V, or 3GP file.')
    }

    stopDetection()
    selectedMediaPath.value = path
    selectedMediaName.value = mediaName(pickedFile.name || path)
    selectedMediaType.value = imageExtensions.includes(extension) ? 'image' : 'video'
    selectedImage.value = null
    detections.value = []
    videoFrames.value = []
    frameSize.value = { width: 0, height: 0 }
    latencyMs.value = null
    isProcessing.value = true

    if (selectedMediaType.value === 'image') {
      await analyzeUploadedImage(path)
    } else {
      await analyzeUploadedVideo(path, selectedMediaName.value)
    }
  } catch (error) {
    detectionError.value = errorText(error)
  } finally {
    isProcessing.value = false
  }
}

async function analyzeUploadedImage(path: string) {
  const imageFile = File.fromPath(path, true)
  if (imageFile.size > MAX_UPLOAD_IMAGE_BYTES) {
    throw new Error('Images must be no larger than 20 MB.')
  }
  const image = await ImageSource.fromFile(imageFile.path)
  if (!image) throw new Error('The selected image could not be opened.')

  selectedImage.value = image
  const resized = await image.resizeAsync(1440)
  const imageBase64 = await resized.toBase64StringAsync('jpeg', 65)
  const response = await api.detect({ image_base64: imageBase64 })
  detections.value = response.detections
  frameSize.value = { width: response.width, height: response.height }
  latencyMs.value = response.latency_ms
  lastFrameTime.value = new Date().toLocaleTimeString()
}

async function analyzeUploadedVideo(path: string, filename: string) {
  const videoFile = File.fromPath(path, true)
  if (videoFile.size <= 0) {
    throw new Error('The selected video file is empty.')
  }
  if (videoFile.size > MAX_UPLOAD_VIDEO_BYTES) {
    throw new Error('Videos must be no larger than 20 MB.')
  }

  const buffer = await getFileAccess().readBufferAsync(videoFile.path)
  const response = await api.detectVideo({
    filename,
    video_base64: encodeBase64(new Uint8Array(buffer)),
  })
  videoFrames.value = response.frames
  latencyMs.value = response.latency_ms
  if (response.frames.length) {
    const firstFrame = response.frames[0]
    detections.value = firstFrame.detections
    frameSize.value = { width: firstFrame.width, height: firstFrame.height }
  }
}

function clearMedia() {
  selectedMediaPath.value = ''
  selectedMediaName.value = ''
  selectedMediaType.value = ''
  selectedImage.value = null
  detections.value = []
  videoFrames.value = []
  frameSize.value = { width: 0, height: 0 }
  latencyMs.value = null
  detectionError.value = ''
}

function enableCamera() {
  clearMedia()
  inputMode.value = 'camera'
  if (props.active) void requestCameraAccess()
}

async function requestCameraAccess() {
  permissionState.value = 'checking'
  permissionMessage.value = 'Checking camera permission…'

  try {
    let result = await check('camera')
    if (result[0] !== 'authorized') {
      result = await request('camera')
    }

    if (result[0] === 'authorized') {
      permissionState.value = 'granted'
      permissionMessage.value = ''
    } else {
      permissionState.value = 'denied'
      permissionMessage.value = 'Camera permission is needed to show the live preview.'
    }
  } catch (error) {
    permissionState.value = 'error'
    permissionMessage.value = `Unable to access the camera: ${errorText(error)}`
  }
}

function updateStageSize(event?: EventData) {
  const stage = event?.object as View | undefined
  const size = cameraView.value?.getActualSize() ?? stage?.getActualSize()
  if (size && size.width > 0 && size.height > 0) {
    stageSize.value = { width: size.width, height: size.height }
  }
}

function onCameraLoaded(event: EventData) {
  cameraView.value = event.object as CameraPlus
  cameraReady.value = true
  updateStageSize()
}

function onCameraUnloaded() {
  stopDetection()
  cameraReady.value = false
  cameraView.value = null
  stageSize.value = { width: 0, height: 0 }
  if (inputMode.value === 'camera') detections.value = []
}

function onCameraError(event: EventData) {
  const cameraError = event as ErrorEvent
  detectionError.value = cameraError.message ?? cameraError.data?.message ?? 'Camera preview failed.'
}

function capturePreview(camera: CameraPlus): Promise<ImageAsset> {
  return new Promise((resolve, reject) => {
    let timeout: ReturnType<typeof setTimeout> | undefined

    const cleanup = () => {
      if (timeout) clearTimeout(timeout)
      camera.off(CameraPlus.photoCapturedEvent, onPhoto)
      camera.off(CameraPlus.errorEvent, onError)
      if (cancelPendingCapture === cancel) cancelPendingCapture = undefined
    }
    const onPhoto = (event: EventData) => {
      cleanup()
      resolve((event as PhotoCapturedEvent).data)
    }
    const onError = (event: EventData) => {
      cleanup()
      const error = event as ErrorEvent
      reject(new Error(error.message ?? error.data?.message ?? 'Camera capture failed.'))
    }
    const cancel = () => {
      cleanup()
      reject(new Error('Camera capture was cancelled.'))
    }

    camera.on(CameraPlus.photoCapturedEvent, onPhoto)
    camera.on(CameraPlus.errorEvent, onError)
    cancelPendingCapture = cancel
    timeout = setTimeout(() => {
      cleanup()
      reject(new Error('Camera capture timed out.'))
    }, 10_000)

    try {
      camera.takePicture({
        confirm: false,
        saveToGallery: false,
        keepAspectRatio: true,
        width: 640,
        height: 480,
      })
    } catch (error) {
      cleanup()
      reject(error)
    }
  })
}

async function analyzeFrame(generation: number): Promise<boolean> {
  if (isProcessing.value || !cameraView.value) return false

  const camera = cameraView.value
  isProcessing.value = true

  try {
    const photo = await capturePreview(camera)
    const source = await ImageSource.fromAsset(photo)
    const imageBase64 = await source.toBase64StringAsync('jpeg', 65)
    const response = await api.detect({ image_base64: imageBase64 })

    if (generation !== detectionGeneration || !props.active) return false

    detections.value = response.detections
    frameSize.value = { width: response.width, height: response.height }
    latencyMs.value = response.latency_ms
    lastFrameTime.value = new Date().toLocaleTimeString()
    detectionError.value = ''
    return true
  } finally {
    isProcessing.value = false
  }
}

async function detectionTick(generation: number) {
  if (generation !== detectionGeneration || !shouldDetect.value) return

  try {
    await analyzeFrame(generation)
  } catch (error) {
    if (generation === detectionGeneration) detectionError.value = errorText(error)
  }

  if (generation === detectionGeneration && shouldDetect.value) {
    pollTimer = setTimeout(() => void detectionTick(generation), 750)
  }
}

function stopDetection() {
  detectionGeneration += 1
  if (pollTimer) clearTimeout(pollTimer)
  pollTimer = undefined
  cancelPendingCapture?.()
}

function startDetection() {
  stopDetection()
  const generation = detectionGeneration
  pollTimer = setTimeout(() => void detectionTick(generation), 150)
}

function retryDetection() {
  detectionError.value = ''
}

async function retryCurrentDetection() {
  if (inputMode.value !== 'upload') {
    retryDetection()
    return
  }
  if (!selectedMediaPath.value || isProcessing.value) return

  detectionError.value = ''
  isProcessing.value = true
  detections.value = []
  videoFrames.value = []
  frameSize.value = { width: 0, height: 0 }
  latencyMs.value = null
  try {
    if (selectedMediaType.value === 'image') {
      await analyzeUploadedImage(selectedMediaPath.value)
    } else if (selectedMediaType.value === 'video') {
      await analyzeUploadedVideo(selectedMediaPath.value, selectedMediaName.value)
    }
  } catch (error) {
    detectionError.value = errorText(error)
  } finally {
    isProcessing.value = false
  }
}

async function takeSnapshot() {
  if (!props.active || isProcessing.value) return

  try {
    const successful = await analyzeFrame(detectionGeneration)
    if (successful) {
      captured.value = true
      if (snapshotTimer) clearTimeout(snapshotTimer)
      snapshotTimer = setTimeout(() => {
        captured.value = false
      }, 1600)
    }
  } catch (error) {
    detectionError.value = errorText(error)
  }
}

watch(shouldDetect, (enabled) => {
  if (enabled) {
    startDetection()
  } else {
    stopDetection()
  }
})

watch(
  () => props.active,
  (active) => {
    if (active && inputMode.value === 'camera') {
      void requestCameraAccess()
    } else if (inputMode.value === 'camera') {
      stopDetection()
      cameraReady.value = false
      cameraView.value = null
      detections.value = []
      frameSize.value = { width: 0, height: 0 }
    }
  },
)

onMounted(() => {
  if (props.active && inputMode.value === 'camera') void requestCameraAccess()
})
</script>
