<template>
  <section class="screen-content">
    <div class="account-card">
      <div class="account-avatar" aria-hidden="true">◯</div>
      <div class="account-copy">
        <div class="account-title">Your account</div>
        <div class="account-detail">Person detection · Blocked Plus</div>
      </div>
      <span class="chevron" aria-hidden="true">›</span>
    </div>

    <h2 class="settings-heading">SERVER</h2>
    <div class="settings-card server-card">
      <div class="settings-row">
        <div class="settings-icon-box" aria-hidden="true">
          <span :class="`status-dot status-dot-${status}`" />
        </div>
        <div class="settings-copy">
          <div class="settings-label">{{ statusLabel }}</div>
          <div class="settings-detail">{{ statusDetail }}</div>
        </div>
        <button
          type="button"
          class="secondary-button small-button"
          :disabled="status === 'checking'"
          @click="checkBackend"
        >
          Check
        </button>
      </div>
    </div>

    <h2 class="settings-heading">SETTINGS</h2>
    <div class="settings-card">
      <button
        v-for="(row, index) in rows"
        :key="row.label"
        type="button"
        :class="index === 0 ? 'settings-row' : 'settings-row settings-row-border'"
        @click="selectedSetting = row.label"
      >
        <div class="settings-icon-box" aria-hidden="true">
          <span class="settings-icon">{{ row.icon }}</span>
        </div>
        <div class="settings-copy">
          <div class="settings-label">{{ row.label }}</div>
          <div class="settings-detail">{{ row.detail }}</div>
        </div>
        <span class="chevron" aria-hidden="true">›</span>
      </button>
    </div>

    <p v-if="selectedSetting" class="settings-selection">{{ selectedSetting }} selected</p>

    <p class="version-label">Blocked 2.4.0 · web</p>
  </section>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { api } from '../api'

const props = defineProps<{ active: boolean }>()

const rows = [
  { icon: '✓', label: 'Privacy & security', detail: 'Encryption and data' },
  { icon: '⌁', label: 'Camera', detail: 'Person mode connected' },
  { icon: '☾', label: 'Appearance', detail: 'System default' },
  { icon: '?', label: 'Help & support', detail: 'Guides and contact' },
]
const selectedSetting = ref('')

// A free hosted backend goes to sleep when nobody uses it; the first request
// after that can take a while. This card shows whether it's awake.
type Status = 'checking' | 'online' | 'offline'
const status = ref<Status>('checking')
const statusError = ref('')

const statusLabel = computed(() =>
  status.value === 'online' ? 'Backend connected' : status.value === 'offline' ? 'Backend not reachable' : 'Checking backend…',
)
const statusDetail = computed(() =>
  status.value === 'offline' ? statusError.value : api.baseUrl.replace(/^https?:\/\//, ''),
)

async function checkBackend() {
  status.value = 'checking'
  try {
    await api.health()
    status.value = 'online'
  } catch (error) {
    status.value = 'offline'
    statusError.value = error instanceof Error ? error.message : 'Unknown error'
  }
}

watch(
  () => props.active,
  (active) => {
    if (active) void checkBackend()
  },
  { immediate: true },
)
</script>
