<template>
  <nav class="bottom-nav" aria-label="Main">
    <button
      v-for="tab in tabs"
      :key="tab.id"
      type="button"
      :class="activeTab === tab.id ? 'nav-item nav-item-active' : 'nav-item'"
      :aria-current="activeTab === tab.id ? 'page' : undefined"
      @click="emit('change', tab.id)"
    >
      <span class="nav-icon" aria-hidden="true">{{ tab.icon }}</span>
      <span class="nav-label">{{ tab.label }}</span>
    </button>
  </nav>
</template>

<script lang="ts">
export type AppTab = 'scan' | 'home'
</script>

<script setup lang="ts">
defineProps<{ activeTab: AppTab }>()
const emit = defineEmits<{ change: [tab: AppTab] }>()

const tabs: { id: AppTab; icon: string; label: string }[] = [
  { id: 'scan', icon: '◉', label: 'Scan' },
  { id: 'home', icon: '⌂', label: 'Home' },
]
</script>
