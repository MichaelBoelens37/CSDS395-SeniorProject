<template>
  <section class="screen-content">
    <div class="vision-title-row">
      <div>
        <div class="eyebrow">YOLO PERSON DETECTION</div>
        <h2 class="screen-title">Live vision</h2>
      </div>
      <span class="status-pill">{{ statusPill }}</span>
    </div>

    <div class="mode-pill">Person mode</div>

    <div class="input-mode-switch" role="tablist">
      <button
        type="button"
        role="tab"
        :aria-selected="inputMode === 'upload'"
        :class="inputMode === 'upload' ? 'mode-button mode-button-active' : 'mode-button'"
        :disabled="isProcessing || isAnalyzing"
        @click="useUpload"
      >
        Upload
      </button>
      <button
        type="button"
        role="tab"
        :aria-selected="inputMode === 'camera'"
        :class="inputMode === 'camera' ? 'mode-button mode-button-active' : 'mode-button'"
        :disabled="isProcessing || isAnalyzing"
        @click="useCamera"
      >
        Live camera
      </button>
    </div>

    <div v-if="inputMode === 'upload'" class="upload-actions">
      <button
        type="button"
        class="primary-button"
        :disabled="isProcessing || isAnalyzing"
        @click="fileInput?.click()"
      >
        Upload image
      </button>
      <button
        v-if="selected"
        type="button"
        class="secondary-button"
        :disabled="isAnalyzing"
        @click="clearImage"
      >
        Clear
      </button>
      <input ref="fileInput" type="file" accept="image/*" hidden @change="onFileChosen" />
    </div>

    <div class="camera-card">
      <div class="camera-stage">
        <!-- Upload: the photo, with the boxes on a wrapper exactly its size. -->
        <div v-if="inputMode === 'upload' && selected" class="media-frame">
          <img :src="selected.dataUrl" alt="Uploaded photo" class="stage-media" />
          <div
            v-for="(box, index) in detections"
            :key="index"
            class="detection-frame"
            :style="boxStyle(box, frameSize)"
          >
            <span class="detection-tag">PERSON {{ Math.round(box.confidence * 100) }}%</span>
          </div>
        </div>

        <div v-else-if="inputMode === 'upload'" class="stage-placeholder">
          <p class="camera-message">Tap Upload image to pick a photo</p>
          <p class="camera-message">YOLO draws a box around each person it finds, with its confidence.</p>
        </div>

        <!-- Live camera -->
        <div v-show="inputMode === 'camera' && cameraState === 'on'" class="media-frame">
          <video ref="videoEl" class="stage-media" autoplay muted playsinline />
          <div
            v-for="(box, index) in detections"
            :key="index"
            class="detection-frame"
            :style="boxStyle(box, frameSize)"
          >
            <span class="detection-tag">PERSON {{ Math.round(box.confidence * 100) }}%</span>
          </div>
        </div>

        <div v-if="inputMode === 'camera' && cameraState !== 'on'" class="stage-placeholder">
          <p class="camera-message">{{ cameraMessage }}</p>
          <button
            v-if="cameraState === 'error'"
            type="button"
            class="primary-button"
            @click="startCamera"
          >
            Allow camera
          </button>
        </div>

        <span v-if="inputMode === 'camera' ? cameraState === 'on' : selected" class="camera-timestamp">
          {{ inputMode === 'camera' ? `${isLive ? 'LIVE' : 'PAUSED'} · ${lastFrameTime || 'Waiting for frame'}` : 'UPLOADED IMAGE' }}
        </span>

        <div v-if="captured" class="snapshot-overlay">
          <span class="snapshot-toast">✓ Frame analyzed</span>
        </div>

        <div v-if="inputMode === 'camera' && cameraState === 'on'" class="camera-controls">
          <button
            type="button"
            class="camera-control"
            :aria-label="isLive ? 'Pause detection' : 'Resume detection'"
            @click="isLive = !isLive"
          >
            {{ isLive ? 'Ⅱ' : '▶' }}
          </button>
          <button
            type="button"
            class="camera-control camera-control-primary"
            aria-label="Analyze this frame now"
            :disabled="isProcessing"
            @click="takeSnapshot"
          >
            ●
          </button>
          <button
            type="button"
            class="camera-control"
            aria-label="Switch camera"
            @click="flipCamera"
          >
            ⟲
          </button>
        </div>

        <div v-if="detectionError" class="detection-error">
          <p class="camera-message">{{ detectionError }}</p>
          <button
            v-if="inputMode === 'camera' || selected"
            type="button"
            class="primary-button"
            :disabled="isProcessing"
            @click="retryCurrentDetection"
          >
            {{ inputMode === 'upload' ? 'Retry upload' : 'Retry detection' }}
          </button>
        </div>
      </div>

      <div class="camera-footer">
        <span class="camera-footer-text">{{ footerText }}</span>
        <span class="camera-footer-accent">{{ latencyText }}</span>
      </div>
    </div>

    <!-- Pattern analysis (POST /api/analyze): Ishika's pipeline on the uploaded photo. -->
    <div v-if="inputMode === 'upload' && selected" class="analysis-section">
      <button
        type="button"
        class="primary-button analysis-button"
        :disabled="isProcessing || isAnalyzing"
        @click="runPatternAnalysis"
      >
        {{ isAnalyzing ? 'Testing patterns…' : analysis ? 'Test patterns again' : 'Test patterns' }}
      </button>
      <p v-if="isAnalyzing" class="analysis-note">
        Covering each body part and printing each pattern on the clothing, then rerunning YOLO.
        This usually takes 10–30 seconds (longer if the server was asleep).
      </p>
      <p v-if="analysisError" class="analysis-error">{{ analysisError }}</p>

      <template v-if="analysis">
        <div class="analysis-card analysis-summary">
          <div>
            <div class="eyebrow">DETECTION</div>
            <div class="analysis-title">
              {{ analysis.person_detected ? 'Person detected' : 'No person detected' }}
            </div>
            <div class="analysis-detail">
              YOLO confidence · detected at {{ pct(analysis.threshold) }} or more
            </div>
          </div>
          <div class="analysis-big-number">{{ pct(analysis.confidence) }}</div>
        </div>

        <p v-if="!analysis.regions.length" class="analysis-note">
          YOLO didn't find a person, so there was nothing to cover or print patterns on.
        </p>

        <template v-else>
          <h3 class="settings-heading analysis-heading">WHAT YOLO RELIES ON</h3>
          <div class="analysis-card">
            <img
              v-if="analysis.heatmap_base64"
              :src="jpegDataUrl(analysis.heatmap_base64)"
              alt="Heatmap of the areas YOLO relies on"
              class="analysis-image"
            />
            <p class="analysis-detail analysis-caption">
              Red areas lower YOLO's confidence most when they're covered.
            </p>
            <div
              v-for="(region, index) in analysis.regions"
              :key="region.region"
              :class="index === 0 ? 'analysis-row' : 'analysis-row analysis-row-border'"
            >
              <div>
                <div class="analysis-label">{{ displayName(region.region) }}</div>
                <div class="analysis-detail">
                  Covered: {{ pct(analysis.confidence) }} → {{ pct(region.confidence_when_covered) }}
                </div>
              </div>
              <span :class="region.drop > 0 ? 'analysis-drop' : 'analysis-drop analysis-drop-none'">
                {{ points(region.drop) }}
              </span>
            </div>
          </div>

          <h3 class="settings-heading analysis-heading">WITH THE PATTERNS</h3>
          <div v-for="(item, index) in analysis.patterns" :key="item.pattern" class="analysis-card">
            <img
              :src="jpegDataUrl(item.image_base64)"
              :alt="`The photo with ${displayName(item.pattern)} on the clothing`"
              class="analysis-image"
            />
            <div class="analysis-row">
              <div>
                <div class="analysis-label">
                  {{ displayName(item.pattern) }}<span v-if="index === 0"> · BEST</span>
                </div>
                <div class="analysis-detail">
                  {{ pct(analysis.confidence) }} → {{ pct(item.confidence_after) }} ·
                  {{ item.still_detected ? 'still detected' : 'NOT detected' }}
                </div>
              </div>
              <span :class="item.drop > 0 ? 'analysis-drop' : 'analysis-drop analysis-drop-none'">
                {{ points(item.drop) }}
              </span>
            </div>
          </div>
        </template>

        <p class="analysis-footnote">
          {{ (analysis.inference_ms / 1000).toFixed(1) }}s on the server ·
          {{ analysis.saved_to_database ? 'saved to the database' : 'not saved to the database' }}
        </p>
      </template>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { ApiError, NetworkError, api } from '../api'
import type { AnalyzeResponse, DetectResponse, PersonDetection } from '../api'
import { type EncodedImage, boxStyle, fileToJpeg, jpegDataUrl, videoFrameToJpeg } from '../image'

const props = defineProps<{ active: boolean }>()

type InputMode = 'upload' | 'camera'
type CameraState = 'off' | 'starting' | 'on' | 'error'

// Longest side of the image sent to the backend. Keeps uploads small and fast.
const MAX_UPLOAD_SIDE = 1440
const MAX_FRAME_SIDE = 640
// Pause between live frames, after the previous answer arrives.
const FRAME_INTERVAL_MS = 750

const inputMode = ref<InputMode>('upload')
const fileInput = ref<HTMLInputElement | null>(null)
const videoEl = ref<HTMLVideoElement | null>(null)

const selected = shallowRef<EncodedImage | null>(null)
const detections = ref<PersonDetection[]>([])
const frameSize = ref({ width: 0, height: 0 })
const latencyMs = ref<number | null>(null)
const lastFrameTime = ref('')
const isProcessing = ref(false)
const detectionError = ref('')

const cameraState = ref<CameraState>('off')
const cameraMessage = ref('Starting camera…')
const facingMode = ref<'environment' | 'user'>('environment')
const isLive = ref(true)
const captured = ref(false)

const analysis = shallowRef<AnalyzeResponse | null>(null)
const isAnalyzing = ref(false)
const analysisError = ref('')

let stream: MediaStream | null = null
let pollTimer: ReturnType<typeof setTimeout> | undefined
let snapshotTimer: ReturnType<typeof setTimeout> | undefined
// Bumped whenever the camera loop stops, so late answers from it are ignored.
let detectionGeneration = 0
// Bumped on every camera start, so only the latest request keeps its stream.
let cameraRequest = 0

const shouldDetect = computed(
  () =>
    inputMode.value === 'camera' &&
    props.active &&
    isLive.value &&
    cameraState.value === 'on' &&
    !detectionError.value,
)

const statusPill = computed(() =>
  inputMode.value === 'camera' ? (isLive.value ? '●  LIVE' : '●  PAUSED') : '●  UPLOAD',
)
const peopleText = computed(() => {
  const count = detections.value.length
  return `${count} ${count === 1 ? 'person' : 'people'} found`
})
const footerText = computed(() => {
  if (inputMode.value === 'upload') {
    if (isProcessing.value) return 'Running YOLO on your image…'
    if (selected.value) return peopleText.value
    return 'Upload an image to analyze'
  }
  if (cameraState.value !== 'on') return 'Camera off'
  if (!isLive.value) return 'Detection paused'
  return peopleText.value
})
const latencyText = computed(() =>
  latencyMs.value === null ? 'Waiting for detection' : `${latencyMs.value}ms · server`,
)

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

function resetAnalysis() {
  analysis.value = null
  analysisError.value = ''
}

// ---- Upload ----

function useUpload() {
  stopCamera()
  inputMode.value = 'upload'
  resetDetections()
  detectionError.value = ''
}

async function onFileChosen(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = '' // so picking the same file again still fires `change`
  if (!file) return

  isProcessing.value = true
  detectionError.value = ''
  resetDetections()
  resetAnalysis()
  try {
    // Show and analyze the same resized image, so box coordinates line up.
    selected.value = await fileToJpeg(file, MAX_UPLOAD_SIDE)
    await detectSelected()
  } catch (error) {
    detectionError.value = errorText(error)
  } finally {
    isProcessing.value = false
  }
}

async function detectSelected() {
  if (!selected.value) return
  const response = await api.detect({ image_base64: selected.value.base64 })
  showDetections(response)
}

function clearImage() {
  selected.value = null
  resetDetections()
  resetAnalysis()
  detectionError.value = ''
}

// ---- Pattern analysis ----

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
  const image = selected.value
  if (!image || isAnalyzing.value) return
  isAnalyzing.value = true
  resetAnalysis()
  try {
    analysis.value = await api.analyze({ image_base64: image.base64 })
  } catch (error) {
    analysisError.value = errorText(error)
  } finally {
    isAnalyzing.value = false
  }
}

// ---- Live camera ----

function useCamera() {
  clearImage()
  inputMode.value = 'camera'
  if (props.active) void startCamera()
}

function cameraErrorMessage(error: unknown): string {
  const name = error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError')
    return "Camera access was blocked. Allow it in your browser's site settings (next to the address bar), then tap Allow camera."
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found on this device.'
  if (name === 'NotReadableError') return 'The camera is being used by another app. Close it and try again.'
  return `Unable to start the camera: ${errorText(error)}`
}

async function startCamera() {
  stopCamera()
  detectionError.value = ''
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraState.value = 'error'
    cameraMessage.value = window.isSecureContext
      ? "This browser doesn't support the camera. Try Safari or Chrome."
      : 'The live camera only works on an https:// address (or localhost). Upload still works here.'
    return
  }

  cameraState.value = 'starting'
  cameraMessage.value = 'Starting camera… allow access if your browser asks.'
  const request = ++cameraRequest
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facingMode.value },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    })
    // The user may have switched away (or flipped the camera again) while the
    // permission prompt was open.
    if (request !== cameraRequest || inputMode.value !== 'camera' || !props.active) {
      media.getTracks().forEach((track) => track.stop())
      cameraState.value = 'off'
      return
    }
    stream = media
    await nextTick()
    const video = videoEl.value
    if (!video) throw new Error('The video element is missing.')
    video.srcObject = media
    await video.play()
    cameraState.value = 'on'
  } catch (error) {
    if (request !== cameraRequest) return
    stopCamera()
    cameraState.value = 'error'
    cameraMessage.value = cameraErrorMessage(error)
  }
}

function stopCamera() {
  cameraRequest += 1 // a camera that is still starting is dropped when it arrives
  stopDetection()
  stream?.getTracks().forEach((track) => track.stop())
  stream = null
  if (videoEl.value) videoEl.value.srcObject = null
  cameraState.value = 'off'
  if (inputMode.value === 'camera') resetDetections()
}

function flipCamera() {
  facingMode.value = facingMode.value === 'environment' ? 'user' : 'environment'
  void startCamera()
}

async function analyzeFrame(generation: number): Promise<boolean> {
  const video = videoEl.value
  if (isProcessing.value || !video || cameraState.value !== 'on') return false
  isProcessing.value = true
  try {
    const frame = videoFrameToJpeg(video, MAX_FRAME_SIDE)
    const response = await api.detect({ image_base64: frame.base64 })
    if (generation !== detectionGeneration) return false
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
    pollTimer = setTimeout(() => void detectionTick(generation), FRAME_INTERVAL_MS)
  }
}

function stopDetection() {
  detectionGeneration += 1
  if (pollTimer) clearTimeout(pollTimer)
  pollTimer = undefined
}

function startDetection() {
  stopDetection()
  const generation = detectionGeneration
  pollTimer = setTimeout(() => void detectionTick(generation), 150)
}

async function takeSnapshot() {
  try {
    if (await analyzeFrame(detectionGeneration)) {
      captured.value = true
      if (snapshotTimer) clearTimeout(snapshotTimer)
      snapshotTimer = setTimeout(() => (captured.value = false), 1600)
    }
  } catch (error) {
    detectionError.value = errorText(error)
  }
}

async function retryCurrentDetection() {
  detectionError.value = ''
  if (inputMode.value !== 'upload' || !selected.value || isProcessing.value) return
  isProcessing.value = true
  resetDetections()
  try {
    await detectSelected()
  } catch (error) {
    detectionError.value = errorText(error)
  } finally {
    isProcessing.value = false
  }
}

watch(shouldDetect, (enabled) => (enabled ? startDetection() : stopDetection()))

// Release the camera when leaving the Scan tab or the browser tab; restart on return.
watch(
  () => props.active,
  (active) => {
    if (inputMode.value !== 'camera') return
    if (active) void startCamera()
    else stopCamera()
  },
)

function onVisibilityChange() {
  if (inputMode.value !== 'camera' || !props.active) return
  if (document.hidden) stopCamera()
  else void startCamera()
}
document.addEventListener('visibilitychange', onVisibilityChange)

onBeforeUnmount(() => {
  document.removeEventListener('visibilitychange', onVisibilityChange)
  stopCamera()
  if (snapshotTimer) clearTimeout(snapshotTimer)
})
</script>
