<template>
  <header class="app-header">
    <div class="brand-icon" aria-hidden="true">◎</div>
    <h1 class="header-title">{{ title || 'Blocked' }}</h1>
    <div class="bell-button" aria-hidden="true">
      <span class="bell-icon">♢</span>
      <span class="notification-dot" />
    </div>
  </header>
</template>

<script setup lang="ts">
defineProps<{ title?: string }>()
</script>
