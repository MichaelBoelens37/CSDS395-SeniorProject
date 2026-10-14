<template>
  <Page actionBarHidden="true" class="page-root">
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
              :text="isLive ? '●  LIVE' : '●  PAUSED'"
              class="status-pill"
              verticalAlignment="bottom"
            />
          </GridLayout>

          <Label text="Person mode" class="mode-pill" />

          <GridLayout rows="*, auto" class="camera-card">
            <GridLayout row="0" class="camera-stage">
              <Image
                :src="personImage"
                stretch="aspectFill"
                class="camera-image"
                :opacity="isLive ? 1 : 0.55"
              />

              <GridLayout rows="auto, *, auto" class="camera-overlay">
                <Label
                  row="0"
                  :text="`${isLive ? 'LIVE' : 'PAUSED'} · 10:42:18`"
                  class="camera-timestamp"
                />

                <GridLayout
                  v-if="isLive"
                  row="1"
                  width="42%"
                  height="70%"
                  class="person-frame"
                  horizontalAlignment="center"
                  verticalAlignment="center"
                >
                  <Label
                    text="PERSON FOUND"
                    class="person-found"
                    verticalAlignment="top"
                    horizontalAlignment="center"
                  />
                </GridLayout>

                <GridLayout
                  v-if="captured"
                  rowSpan="3"
                  class="snapshot-overlay"
                >
                  <Label
                    text="✓  Snapshot saved"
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
                    :text="isLive ? 'Ⅱ' : '▶'"
                    class="camera-control"
                    @tap="isLive = !isLive"
                  />
                  <Button
                    col="1"
                    text="●"
                    class="camera-control camera-control-primary"
                    @tap="takeSnapshot"
                  />
                  <Button col="2" text="⛶" class="camera-control" />
                </GridLayout>
              </GridLayout>
            </GridLayout>

            <GridLayout row="1" columns="*, auto" class="camera-footer">
              <Label
                col="0"
                :text="isLive ? '1 person detected' : 'Detection paused'"
                class="camera-footer-text"
              />
              <Label
                col="1"
                text="People only · 42ms"
                class="camera-footer-accent"
              />
            </GridLayout>
          </GridLayout>
        </StackLayout>
      </ScrollView>
    </GridLayout>
  </Page>
</template>

<script setup lang="ts">
import { ref } from "vue";
import AppHeader from "../components/AppHeader.vue";

const personImage =
  "https://images.unsplash.com/photo-1645119636648-dfd16b047088?crop=entropy&cs=tinysrgb&fit=crop&fm=jpg&q=85&w=1200";

const isLive = ref(true);
const captured = ref(false);

let snapshotTimer: ReturnType<typeof setTimeout> | undefined;

function takeSnapshot() {
  captured.value = true;

  if (snapshotTimer) {
    clearTimeout(snapshotTimer);
  }

  snapshotTimer = setTimeout(() => {
    captured.value = false;
  }, 1600);
}
</script>
