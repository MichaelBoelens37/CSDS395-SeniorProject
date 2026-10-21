<template>
  <GridLayout columns="auto, *, auto" class="app-header">
    <GridLayout col="0" width="36" height="36" class="brand-icon">
      <Label text="◎" class="brand-icon-text" />
    </GridLayout>

    <Label
      col="1"
      :text="title || 'Blocked'"
      class="header-title"
      verticalAlignment="center"
    />

    <GridLayout col="2" width="40" height="40" class="bell-button">
      <Label text="♢" class="bell-icon" />
      <Label text="•" class="notification-dot" />
    </GridLayout>
  </GridLayout>
</template>

<script setup lang="ts">
defineProps<{
  title?: string;
}>();
</script>
