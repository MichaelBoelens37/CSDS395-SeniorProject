<script setup lang="ts">
import { computed, onMounted, ref } from 'nativescript-vue'
import { api } from '../api'

type State = 'checking' | 'up' | 'down'

const state = ref<State>('checking')
const appName = ref('')

// Styled like a detector's bounding box: the tag shows a "confidence" for the backend.
const tag = computed(() =>
  state.value === 'up' ? 'backend 1.00' : state.value === 'down' ? 'backend 0.00' : 'backend …',
)

async function check() {
  state.value = 'checking'
  try {
    const res = await api.health()
    appName.value = res.app
    state.value = 'up'
  } catch {
    state.value = 'down'
  }
}

onMounted(check)
</script>

<template>
  <StackLayout class="status" :class="state">
    <Label class="status-tag" :text="tag" horizontalAlignment="left" />
    <StackLayout class="status-body">
      <Label v-if="state === 'checking'" class="body" text="Checking the backend…" />
      <Label v-else-if="state === 'up'" class="body" textWrap="true" :text="`Connected to ${appName}.`" />
      <template v-else>
        <Label class="body" textWrap="true" :text="`Can't reach the backend at ${api.baseUrl}.`" />
        <Label
          class="body muted"
          textWrap="true"
          text="Start it from backend/ with: uvicorn app.main:app --reload --host 0.0.0.0"
        />
        <Button class="btn" text="Check again" @tap="check" />
      </template>
    </StackLayout>
  </StackLayout>
</template>
