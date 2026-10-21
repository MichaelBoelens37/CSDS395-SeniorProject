<template>
    <GridLayout rows="auto, *">
      <AppHeader row="0" />

      <ScrollView row="1">
        <StackLayout class="screen-content">
          <GridLayout columns="*, auto" class="vision-title-row">
            <StackLayout col="0">
              <Label text="PEOPLE ONLY" class="eyebrow" />
              <Label text="Find people" class="screen-title" />
            </StackLayout>

            <Label
              col="1"
              :text="`●  ${phaseLabel}`"
              class="status-pill"
              verticalAlignment="bottom"
            />
          </GridLayout>

          <Label text="Person mode" class="mode-pill" />

          <GridLayout rows="*, auto" class="camera-card">
            <GridLayout row="0" class="camera-stage" @layoutChanged="onStageLayout">
              <Image
                v-if="photo"
                :src="photo"
                :stretch="STRETCH"
                class="camera-image"
              />
              <Label
                v-else
                text="Tap ● to take a photo"
                class="camera-empty-hint"
                horizontalAlignment="center"
                verticalAlignment="center"
              />

              <!-- Detected people, positioned over the photo. -->
              <AbsoluteLayout v-if="photo && result">
                <GridLayout
                  v-for="(box, index) in overlayBoxes"
                  :key="index"
                  :left="box.left"
                  :top="box.top"
                  :width="box.width"
                  :height="box.height"
                  class="detection-box"
                >
                  <Label
                    :text="box.label"
                    class="detection-tag"
                    verticalAlignment="top"
                    horizontalAlignment="left"
                  />
                </GridLayout>
              </AbsoluteLayout>

              <GridLayout rows="auto, *, auto" class="camera-overlay">
                <Label
                  row="0"
                  :text="`${phaseLabel} · ${capturedAtLabel}`"
                  class="camera-timestamp"
                />

                <GridLayout
                  v-if="isBusy"
                  rowSpan="3"
                  class="snapshot-overlay"
                >
                  <Label
                    :text="phase === 'capturing' ? 'Opening camera…' : 'Analyzing…'"
                    class="snapshot-toast"
                    horizontalAlignment="center"
                    verticalAlignment="center"
                  />
                </GridLayout>

                <GridLayout
                  row="2"
                  columns="auto, auto, auto"
                  class="camera-controls"
                  horizontalAlignment="center"
                >
                  <Button
                    col="0"
                    text="↺"
                    class="camera-control"
                    :isEnabled="!isBusy && photo !== null"
                    @tap="clearPhoto"
                  />
                  <Button
                    col="1"
                    text="●"
                    class="camera-control camera-control-primary"
                    :isEnabled="!isBusy"
                    @tap="captureAndDetect"
                  />
                  <Button col="2" text="⛶" class="camera-control" />
                </GridLayout>
              </GridLayout>
            </GridLayout>

            <GridLayout row="1" columns="*, auto" class="camera-footer">
              <Label
                col="0"
                :text="footerText"
                textWrap="true"
                :class="phase === 'error' ? 'camera-footer-text camera-footer-error' : 'camera-footer-text'"
              />
              <Label
                col="1"
                :text="result ? `People only · ${result.inference_ms}ms` : 'People only'"
                class="camera-footer-accent"
              />
            </GridLayout>
          </GridLayout>

          <Label text="TEST CONDITION" class="eyebrow condition-heading" />
          <TextField
            v-model="condition"
            hint="e.g. black hoodie, indoor"
            maxLength="100"
            returnKeyType="done"
            class="condition-input"
          />
          <Label
            :text="`Saved with each photo · session ${sessionId}`"
            class="condition-note"
          />
        </StackLayout>
      </ScrollView>
    </GridLayout>
</template>

<script setup lang="ts">
import { computed, ref, shallowRef } from "nativescript-vue";
import type { EventData, ImageSource, View } from "@nativescript/core";
import AppHeader from "../components/AppHeader.vue";
import { api, type DetectResponse } from "../api";
import { capturePhoto, CameraError } from "../vision/camera";
import {
  describeDetectError,
  makeSessionId,
  mapBoxesToView,
  summarizeDetections,
  type Size,
  type Stretch,
} from "../vision/overlay";

type Phase = "ready" | "capturing" | "analyzing" | "done" | "error";

// The overlay math has to use the same stretch mode as the <Image>.
const STRETCH: Stretch = "aspectFill";

// One id per app launch; the backend writes it to every CSV row.
const sessionId = makeSessionId(new Date());

const phase = ref<Phase>("ready");
// shallowRef: Vue shouldn't make a native image object deeply reactive.
const photo = shallowRef<ImageSource | null>(null);
const result = ref<DetectResponse | null>(null);
const errorMessage = ref("");
const capturedAt = ref<Date | null>(null);
const condition = ref("");
const stageSize = ref<Size>({ width: 0, height: 0 });

const isBusy = computed(() => phase.value === "capturing" || phase.value === "analyzing");

const phaseLabel = computed(() => {
  switch (phase.value) {
    case "capturing":
      return "CAMERA";
    case "analyzing":
      return "ANALYZING";
    case "done":
      return "RESULT";
    case "error":
      return "ERROR";
    default:
      return "READY";
  }
});

const capturedAtLabel = computed(() =>
  capturedAt.value ? capturedAt.value.toLocaleTimeString() : "--:--:--",
);

const overlayBoxes = computed(() => {
  if (!result.value) return [];
  return mapBoxesToView(
    result.value.detections,
    { width: result.value.image_width, height: result.value.image_height },
    stageSize.value,
    STRETCH,
  );
});

const footerText = computed(() => {
  if (phase.value === "error") return errorMessage.value;
  if (phase.value === "analyzing") return "Sending photo to the detector…";
  if (!result.value) return "Take a photo to detect people";
  const summary = summarizeDetections(result.value.person_count);
  return result.value.logged ? summary : `${summary} · not saved to CSV`;
});

function onStageLayout(args: EventData) {
  const size = (args.object as View).getActualSize();
  if (size.width !== stageSize.value.width || size.height !== stageSize.value.height) {
    stageSize.value = { width: size.width, height: size.height };
  }
}

function clearPhoto() {
  photo.value = null;
  result.value = null;
  capturedAt.value = null;
  errorMessage.value = "";
  phase.value = "ready";
}

async function captureAndDetect() {
  if (isBusy.value) return;
  const previousPhase = phase.value;
  phase.value = "capturing";
  errorMessage.value = "";

  let captured;
  try {
    captured = await capturePhoto();
  } catch (error) {
    phase.value = "error";
    errorMessage.value =
      error instanceof CameraError ? error.message : "The camera could not take a photo.";
    return;
  }

  if (!captured) {
    // User backed out of the camera; keep whatever was on screen.
    phase.value = previousPhase === "error" ? "ready" : previousPhase;
    return;
  }

  photo.value = captured.image;
  result.value = null;
  capturedAt.value = new Date();
  phase.value = "analyzing";

  try {
    result.value = await api.detect({
      image_base64: captured.base64,
      session_id: sessionId,
      condition: condition.value.trim() || undefined,
    });
    phase.value = "done";
  } catch (error) {
    phase.value = "error";
    errorMessage.value = describeDetectError(error, api.baseUrl);
  }
}
</script>
