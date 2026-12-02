<template>
  <GridLayout rows="auto, *">
    <AppHeader row="0" title="Scan" />

    <ScrollView row="1">
      <StackLayout class="screen-content">
        <GridLayout columns="*, auto" class="vision-title-row">
          <StackLayout col="0">
            <Label text="YOLO PERSON DETECTION" class="eyebrow" />
            <Label text="Live vision" class="screen-title" />
          </StackLayout>

          <Label
            col="1"
            :text="inputMode === 'camera' ? (isLive ? '●  LIVE' : '●  PAUSED') : '●  UPLOAD'"
            class="status-pill"
            verticalAlignment="bottom"
          />
        </GridLayout>

        <Label text="Person mode" class="mode-pill" />

        <GridLayout columns="*, *" class="input-mode-switch">
          <Button
            col="0"
            text="Upload"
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

        <GridLayout v-if="inputMode === 'upload'" columns="*, auto" class="upload-actions">
          <Button
            col="0"
            text="Upload image"
            class="primary-button"
            :isEnabled="!isProcessing && !isAnalyzing"
            @tap="uploadImage"
          />
          <Button
            v-if="selectedImage"
            col="1"
            text="Clear"
            class="secondary-button"
            :isEnabled="!isAnalyzing"
            @tap="clearImage"
          />
        </GridLayout>

        <GridLayout rows="*, auto" class="camera-card">
          <GridLayout
            row="0"
            rows="auto, *, auto"
            class="camera-stage"
            @layoutChanged="updateStageSize"
          >
            <LiveCamera
              v-if="isIOS && inputMode === 'camera' && active && permissionState === 'granted'"
              rowSpan="3"
              class="camera-preview"
              @loaded="onCameraLoaded"
              @unloaded="onCameraUnloaded"
              @errorEvent="onCameraError"
            />

            <CameraPlus
              v-else-if="inputMode === 'camera' && active && permissionState === 'granted'"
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

            <!-- aspectFit so the whole photo (and every box) stays visible. -->
            <Image
              v-else-if="inputMode === 'upload' && selectedImage"
              rowSpan="3"
              :src="selectedImage"
              stretch="aspectFit"
              class="uploaded-image"
            />

            <GridLayout
              v-else-if="inputMode === 'upload'"
              rowSpan="3"
              class="video-result-panel"
            >
              <StackLayout horizontalAlignment="center" verticalAlignment="center">
                <Label text="Tap Upload image to pick a photo" class="camera-message" textWrap="true" />
                <Label
                  text="YOLO draws a box around each person it finds, with its confidence."
                  class="camera-message"
                  textWrap="true"
                />
              </StackLayout>
            </GridLayout>

            <AbsoluteLayout
              v-if="inputMode === 'camera' || selectedImage"
              rowSpan="3"
              class="detection-layer"
            >
              <GridLayout
                v-for="(box, index) in projectedDetections"
                :key="index"
                :left="box.left"
                :top="box.top"
                :width="box.width"
                :height="box.height"
                class="detection-frame person-detection-frame"
              >
                <Label
                  :text="`PERSON ${Math.round(box.confidence * 100)}%`"
                  class="detection-tag"
                  verticalAlignment="top"
                  horizontalAlignment="left"
                />
              </GridLayout>
            </AbsoluteLayout>

            <GridLayout
              v-if="inputMode === 'camera' || selectedImage"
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
                  v-if="permissionState === 'denied' && isIOS"
                  text="Open Settings"
                  class="primary-button"
                  @tap="openAppSettings"
                />
                <Button
                  v-else-if="permissionState === 'denied' || permissionState === 'error'"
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
                v-if="inputMode === 'camera' || selectedImage"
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

        <!-- Pattern analysis (POST /api/analyze): Ishika's pipeline on the uploaded photo. -->
        <StackLayout v-if="inputMode === 'upload' && selectedImage" class="analysis-section">
          <Button
            :text="isAnalyzing ? 'Testing patterns…' : analysis ? 'Test patterns again' : 'Test patterns'"
            class="primary-button analysis-button"
            :isEnabled="!isProcessing && !isAnalyzing"
            @tap="runPatternAnalysis"
          />
          <Label
            v-if="isAnalyzing"
            text="Covering each body part and printing each pattern on the clothing, then rerunning YOLO. This takes about 20 seconds."
            class="analysis-note"
            textWrap="true"
          />
          <Label v-if="analysisError" :text="analysisError" class="analysis-error" textWrap="true" />

          <StackLayout v-if="analysis">
            <GridLayout columns="*, auto" class="analysis-card">
              <StackLayout col="0">
                <Label text="DETECTION" class="eyebrow" />
                <Label
                  :text="analysis.response.person_detected ? 'Person detected' : 'No person detected'"
                  class="analysis-title"
                />
                <Label
                  :text="`YOLO confidence · detected at ${pct(analysis.response.threshold)} or more`"
                  class="analysis-detail"
                  textWrap="true"
                />
              </StackLayout>
              <Label
                col="1"
                :text="pct(analysis.response.confidence)"
                class="analysis-big-number"
                verticalAlignment="center"
              />
            </GridLayout>

            <Label
              v-if="!analysis.response.regions.length"
              text="YOLO didn't find a person, so there was nothing to cover or print patterns on."
              class="analysis-note"
              textWrap="true"
            />

            <StackLayout v-if="analysis.response.regions.length">
              <Label text="WHAT YOLO RELIES ON" class="settings-heading analysis-heading" />
              <StackLayout class="analysis-card">
                <Image
                  v-if="analysis.heatmap"
                  :src="analysis.heatmap"
                  stretch="aspectFit"
                  class="analysis-image"
                />
                <Label
                  text="Red areas lower YOLO's confidence most when they're covered."
                  class="analysis-detail analysis-caption"
                  textWrap="true"
                />
                <GridLayout
                  v-for="(region, index) in analysis.response.regions"
                  :key="region.region"
                  columns="*, auto"
                  :class="index === 0 ? 'analysis-row' : 'analysis-row analysis-row-border'"
                >
                  <StackLayout col="0">
                    <Label :text="displayName(region.region)" class="analysis-label" />
                    <Label
                      :text="`Covered: ${pct(analysis.response.confidence)} → ${pct(region.confidence_when_covered)}`"
                      class="analysis-detail"
                    />
                  </StackLayout>
                  <Label
                    col="1"
                    :text="points(region.drop)"
                    :class="region.drop > 0 ? 'analysis-drop' : 'analysis-drop analysis-drop-none'"
                    verticalAlignment="center"
                  />
                </GridLayout>
              </StackLayout>

              <Label text="WITH THE PATTERNS" class="settings-heading analysis-heading" />
              <StackLayout
                v-for="(item, index) in analysis.patterns"
                :key="item.result.pattern"
                class="analysis-card"
              >
                <Image :src="item.image" stretch="aspectFit" class="analysis-image" />
                <GridLayout columns="*, auto" class="analysis-row">
                  <StackLayout col="0">
                    <Label
                      :text="index === 0 ? `${displayName(item.result.pattern)}  ·  BEST` : displayName(item.result.pattern)"
                      class="analysis-label"
                    />
                    <Label
                      :text="`${pct(analysis.response.confidence)} → ${pct(item.result.confidence_after)} · ${item.result.still_detected ? 'still detected' : 'NOT detected'}`"
                      class="analysis-detail"
                      textWrap="true"
                    />
                  </StackLayout>
                  <Label
                    col="1"
                    :text="points(item.result.drop)"
                    :class="item.result.drop > 0 ? 'analysis-drop' : 'analysis-drop analysis-drop-none'"
                    verticalAlignment="center"
                  />
                </GridLayout>
              </StackLayout>
            </StackLayout>

            <Label
              :text="`${(analysis.response.inference_ms / 1000).toFixed(1)}s on the server · ${analysis.response.saved_to_database ? 'saved to the database' : 'not saved to the database'}`"
              class="analysis-footnote"
              textWrap="true"
            />
          </StackLayout>
        </StackLayout>
      </StackLayout>
    </ScrollView>
  </GridLayout>
</template>

<script setup lang="ts">
import { check, request } from '@nativescript-community/perms'
import { ImageSource, isIOS } from '@nativescript/core'
import type { EventData, ImageAsset, View } from '@nativescript/core'
import { ImagePickerMediaType, create as createImagePicker } from '@nativescript/imagepicker'
// Type-only: the plugin itself is loaded lazily by registerElement in app.ts,
// so the app still starts where its native code is missing (e.g. `ns preview`).
import type {
  CameraPlus,
  ErrorEvent,
  PhotoCapturedEvent,
} from '@nstudio/nativescript-camera-plus'
// Type-only for the same reason: <LiveCamera> is a registered element, and a
// value import would make Vue treat it as a component.
import type { LiveCamera } from '../vision/live-camera'
import { openAppSettings, requestCameraPermission } from '../vision/live-camera'
import { computed, onMounted, ref, shallowRef, watch } from 'nativescript-vue'
import AppHeader from '../components/AppHeader.vue'
import { ApiError, NetworkError, api } from '../api'
import type { AnalyzeResponse, DetectResponse, PatternResult, PersonDetection } from '../api/types'
import { projectDetections } from '../vision/geometry'

const props = defineProps<{ active: boolean }>()
type PermissionState = 'checking' | 'granted' | 'denied' | 'error'
type InputMode = 'upload' | 'camera'

// Same strings as CameraPlus.photoCapturedEvent / CameraPlus.errorEvent.
const PHOTO_CAPTURED_EVENT = 'photoCapturedEvent'
const CAMERA_ERROR_EVENT = 'errorEvent'
// Longest side of the image sent to the backend. Keeps uploads small and fast.
const MAX_UPLOAD_SIDE = 1440

const permissionState = ref<PermissionState>('checking')
const permissionMessage = ref('Choose Live camera to request camera access.')
const inputMode = ref<InputMode>('upload')
const isLive = ref(true)
const isProcessing = ref(false)
const captured = ref(false)
const detectionError = ref('')
const detections = ref<PersonDetection[]>([])
const selectedImage = shallowRef<ImageSource | null>(null)
const frameSize = ref({ width: 0, height: 0 })
const stageSize = ref({ width: 0, height: 0 })
const latencyMs = ref<number | null>(null)
const lastFrameTime = ref('')

// Pattern analysis of the uploaded photo. Images arrive as base64 JPEGs and are
// decoded once here rather than on every render.
interface AnalysisView {
  response: AnalyzeResponse
  heatmap: ImageSource | null
  patterns: { result: PatternResult; image: ImageSource }[]
}
const analysis = shallowRef<AnalysisView | null>(null)
const isAnalyzing = ref(false)
const analysisError = ref('')

// LiveCamera on iOS (works in `ns preview`); CameraPlus on Android (needs a full build).
type CameraView = LiveCamera | CameraPlus
const cameraView = shallowRef<CameraView | null>(null)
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
  projectDetections(
    detections.value,
    frameSize.value,
    stageSize.value,
    inputMode.value === 'upload' ? 'fit' : 'fill',
  ),
)
const peopleText = computed(() => {
  const count = detections.value.length
  return `${count} ${count === 1 ? 'person' : 'people'} found`
})
const footerText = computed(() => {
  if (!props.active) return 'Camera stopped'
  if (inputMode.value === 'upload') {
    if (isProcessing.value) return 'Running YOLO on your image…'
    if (selectedImage.value) return peopleText.value
    return 'Upload an image to analyze'
  }
  if (!cameraReady.value) return 'Starting camera…'
  if (!isLive.value) return 'Detection paused'
  return peopleText.value
})
const latencyText = computed(() =>
  latencyMs.value === null ? 'Waiting for detection' : `${latencyMs.value}ms · server`,
)

let pollTimer: ReturnType<typeof setTimeout> | undefined
let snapshotTimer: ReturnType<typeof setTimeout> | undefined
let detectionGeneration = 0
let cancelPendingCapture: (() => void) | undefined

function errorText(error: unknown): string {
  if (error instanceof ApiError || error instanceof NetworkError) return error.message
  return error instanceof Error ? error.message : 'An unexpected camera or detection error occurred.'
}

function showDetections(response: DetectResponse) {
  detections.value = response.detections
  frameSize.value = { width: response.image_width, height: response.image_height }
  latencyMs.value = response.inference_ms
  lastFrameTime.value = new Date().toLocaleTimeString()
}

function resetDetections() {
  detections.value = []
  frameSize.value = { width: 0, height: 0 }
  latencyMs.value = null
}

async function uploadImage() {
  inputMode.value = 'upload'
  detectionError.value = ''

  try {
    const picker = createImagePicker({
      mode: 'single',
      mediaType: ImagePickerMediaType.Image,
      android: { use_photo_picker: true },
    })
    const access = await picker.authorize()
    if (!access.authorized) {
      throw new Error('Photo library access is needed to upload an image.')
    }
    const [selection] = await picker.present()
    if (!selection) return

    stopDetection()
    isProcessing.value = true
    resetDetections()
    resetAnalysis()

    const original = await ImageSource.fromAsset(selection.asset as ImageAsset)
    // Show and analyze the same resized image, so box coordinates line up.
    selectedImage.value = await original.resizeAsync(MAX_UPLOAD_SIDE)
    await analyzeImage(selectedImage.value)
  } catch (error) {
    detectionError.value = errorText(error)
  } finally {
    isProcessing.value = false
  }
}

async function analyzeImage(image: ImageSource) {
  const imageBase64 = await image.toBase64StringAsync('jpeg', 80)
  // These show up in the `ns preview` / `ns run` terminal.
  console.log(
    `[vision] sending ${image.width}x${image.height} image (${Math.round(imageBase64.length / 1024)} KB) to ${api.baseUrl}/api/detect`,
  )
  const response = await api.detect({ image_base64: imageBase64 })
  console.log(`[vision] ${response.person_count} people found in ${response.inference_ms}ms`)
  showDetections(response)
}

function clearImage() {
  selectedImage.value = null
  resetDetections()
  resetAnalysis()
  detectionError.value = ''
}

function resetAnalysis() {
  analysis.value = null
  analysisError.value = ''
}

function pct(value: number): string {
  return `${Math.round(value * 100)}%`
}

// Confidence points: a drop of 0.17 is shown as "−17.0 pts".
function points(drop: number): string {
  const sign = drop > 0 ? '−' : drop < 0 ? '+' : '±'
  return `${sign}${Math.abs(drop * 100).toFixed(1)} pts`
}

// "torso / clothing" -> "Torso / clothing", "pattern_2" -> "Pattern 2"
function displayName(name: string): string {
  const spaced = name.replace(/[_-]+/g, ' ').trim()
  return spaced.charAt(0).toUpperCase() + spaced.slice(1)
}

async function runPatternAnalysis() {
  const image = selectedImage.value
  if (!image || isAnalyzing.value) return
  isAnalyzing.value = true
  resetAnalysis()

  try {
    const imageBase64 = await image.toBase64StringAsync('jpeg', 85)
    console.log(
      `[vision] sending ${image.width}x${image.height} image to ${api.baseUrl}/api/analyze`,
    )
    const response = await api.analyze({ image_base64: imageBase64 })
    console.log(
      `[vision] analysis done in ${response.inference_ms}ms, best pattern: ${response.best_pattern}`,
    )
    analysis.value = {
      response,
      heatmap: response.heatmap_base64 ? ImageSource.fromBase64Sync(response.heatmap_base64) : null,
      patterns: response.patterns.map((result) => ({
        result,
        image: ImageSource.fromBase64Sync(result.image_base64),
      })),
    }
  } catch (error) {
    analysisError.value = errorText(error)
  } finally {
    isAnalyzing.value = false
  }
}

function enableCamera() {
  clearImage()
  inputMode.value = 'camera'
  if (props.active) void requestCameraAccess()
}

async function requestCameraAccess() {
  permissionState.value = 'checking'
  permissionMessage.value = 'Checking camera permission…'

  try {
    let granted: boolean
    if (isIOS) {
      granted = (await requestCameraPermission()) === 'granted'
    } else {
      let result = await check('camera')
      if (result[0] !== 'authorized') {
        result = await request('camera')
      }
      granted = result[0] === 'authorized'
    }

    if (granted) {
      permissionState.value = 'granted'
      permissionMessage.value = ''
    } else {
      permissionState.value = 'denied'
      // iOS only shows its prompt once; after a "no" it has to be changed in Settings.
      permissionMessage.value = isIOS
        ? 'Camera access is turned off. Turn it on in Settings to use the live camera.'
        : 'Camera permission is needed to show the live preview.'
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
  cameraView.value = event.object as CameraView
  cameraReady.value = true
  updateStageSize()
}

function onCameraUnloaded() {
  stopDetection()
  cameraReady.value = false
  cameraView.value = null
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
      camera.off(PHOTO_CAPTURED_EVENT, onPhoto)
      camera.off(CAMERA_ERROR_EVENT, onError)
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

    camera.on(PHOTO_CAPTURED_EVENT, onPhoto)
    camera.on(CAMERA_ERROR_EVENT, onError)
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

async function captureFrameBase64(camera: CameraView): Promise<string> {
  if ('captureJpegBase64' in camera) return camera.captureJpegBase64()
  const photo = await capturePreview(camera)
  const source = await ImageSource.fromAsset(photo)
  return source.toBase64StringAsync('jpeg', 65)
}

async function analyzeFrame(generation: number): Promise<boolean> {
  if (isProcessing.value || !cameraView.value) return false

  const camera = cameraView.value
  isProcessing.value = true

  try {
    const imageBase64 = await captureFrameBase64(camera)
    const response = await api.detect({ image_base64: imageBase64 })

    if (generation !== detectionGeneration || !props.active) return false

    showDetections(response)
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

async function retryCurrentDetection() {
  detectionError.value = ''
  if (inputMode.value !== 'upload' || !selectedImage.value || isProcessing.value) return

  isProcessing.value = true
  resetDetections()
  try {
    await analyzeImage(selectedImage.value)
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
