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
            :text="isLive ? '●  LIVE' : '●  PAUSED'"
            class="status-pill"
            verticalAlignment="bottom"
          />
        </GridLayout>

        <Label text="Face + person" class="mode-pill" />

        <GridLayout rows="*, auto" class="camera-card">
          <GridLayout
            row="0"
            rows="auto, *, auto"
            class="camera-stage"
            @layoutChanged="updateStageSize"
          >
            <CameraPlus
              v-if="active && permissionState === 'granted'"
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

            <AbsoluteLayout rowSpan="3" class="detection-layer">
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

            <GridLayout rowSpan="3" rows="auto, *, auto" class="camera-overlay">
              <Label
                row="0"
                :text="`${isLive ? 'LIVE' : 'PAUSED'} · ${lastFrameTime || 'Waiting for frame'}`"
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
              v-if="permissionState !== 'granted'"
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
              <Button text="Retry detection" class="primary-button" @tap="retryDetection" />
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
import { ImageSource } from '@nativescript/core'
import type { EventData, ImageAsset } from '@nativescript/core'
import {
  CameraPlus,
  type ErrorEvent,
  type PhotoCapturedEvent,
} from '@nstudio/nativescript-camera-plus'
import { computed, onMounted, ref, shallowRef, watch } from 'nativescript-vue'
import AppHeader from '../components/AppHeader.vue'
import { ApiError, api } from '../api'
import type { Detection } from '../api/types'
import { projectDetections } from '../vision/geometry'

const props = defineProps<{ active: boolean }>()
type PermissionState = 'checking' | 'granted' | 'denied' | 'error'

const permissionState = ref<PermissionState>('checking')
const permissionMessage = ref('Checking camera permission…')
const isLive = ref(true)
const isProcessing = ref(false)
const captured = ref(false)
const detectionError = ref('')
const detections = ref<Detection[]>([])
const frameSize = ref({ width: 0, height: 0 })
const stageSize = ref({ width: 0, height: 0 })
const latencyMs = ref<number | null>(null)
const lastFrameTime = ref('')

const cameraView = shallowRef<CameraPlus | null>(null)
const cameraReady = ref(false)
const shouldDetect = computed(
  () => props.active && isLive.value && cameraReady.value && !detectionError.value,
)
const projectedDetections = computed(() =>
  projectDetections(detections.value, frameSize.value, stageSize.value),
)
const faceCount = computed(() => detections.value.filter((item) => item.label === 'face').length)
const personCount = computed(() => detections.value.filter((item) => item.label === 'person').length)
const footerText = computed(() => {
  if (!props.active) return 'Camera stopped'
  if (!cameraReady.value) return 'Starting camera…'
  if (!isLive.value) return 'Detection paused'
  return `${faceCount.value} faces · ${personCount.value} people`
})
const latencyText = computed(() =>
  latencyMs.value === null ? 'Waiting for detection' : `${latencyMs.value}ms · CPU`,
)

let pollTimer: ReturnType<typeof setTimeout> | undefined
let snapshotTimer: ReturnType<typeof setTimeout> | undefined
let detectionGeneration = 0
let cancelPendingCapture: (() => void) | undefined

function errorText(error: unknown): string {
  if (error instanceof ApiError) return error.message
  return error instanceof Error ? error.message : 'An unexpected camera or detection error occurred.'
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

function updateStageSize() {
  const size = cameraView.value?.getActualSize()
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
  detections.value = []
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
    if (active) {
      void requestCameraAccess()
    } else {
      stopDetection()
      cameraReady.value = false
      cameraView.value = null
      detections.value = []
      frameSize.value = { width: 0, height: 0 }
    }
  },
)

onMounted(() => {
  if (props.active) void requestCameraAccess()
})
</script>
