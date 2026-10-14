<template>
  <Page actionBarHidden="true" class="page-root">
    <GridLayout rows="auto, *">
      <AppHeader row="0" title="Home" />

      <ScrollView row="1">
        <StackLayout class="screen-content">
          <GridLayout columns="auto, *, auto" class="account-card">
            <GridLayout col="0" width="56" height="56" class="account-avatar">
              <Label text="◯" class="account-avatar-text" />
            </GridLayout>

            <StackLayout col="1" class="account-copy">
              <Label text="Your account" class="account-title" />
              <Label
                text="Person detection · Blocked Plus"
                class="account-detail"
              />
            </StackLayout>

            <Label col="2" text="›" class="chevron" />
          </GridLayout>

          <Label text="SETTINGS" class="settings-heading" />

          <StackLayout class="settings-card">
            <GridLayout
              v-for="(row, index) in rows"
              :key="row.label"
              columns="auto, *, auto"
              :class="index === 0 ? 'settings-row' : 'settings-row settings-row-border'"
              @tap="selectedSetting = row.label"
            >
              <GridLayout col="0" width="36" height="36" class="settings-icon-box">
                <Label :text="row.icon" class="settings-icon" />
              </GridLayout>

              <StackLayout col="1" class="settings-copy">
                <Label :text="row.label" class="settings-label" />
                <Label :text="row.detail" class="settings-detail" />
              </StackLayout>

              <Label col="2" text="›" class="chevron" />
            </GridLayout>
          </StackLayout>

          <Label
            v-if="selectedSetting"
            :text="`${selectedSetting} selected`"
            class="settings-selection"
          />

          <Label text="Blocked 2.4.0" class="version-label" />
        </StackLayout>
      </ScrollView>
    </GridLayout>
  </Page>
</template>

<script setup lang="ts">
import { ref } from "vue";
import AppHeader from "../components/AppHeader.vue";

const rows = [
  { icon: "✓", label: "Privacy & security", detail: "Encryption and data" },
  { icon: "⌁", label: "Camera", detail: "Person mode connected" },
  { icon: "☾", label: "Appearance", detail: "System default" },
  { icon: "?", label: "Help & support", detail: "Guides and contact" },
];

const selectedSetting = ref("");
</script>
