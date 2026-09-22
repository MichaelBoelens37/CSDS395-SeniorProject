<script setup lang="ts">
import { ref } from 'nativescript-vue'
import { api, ApiError, type EchoResponse } from '../api'

const message = ref('')
const result = ref<EchoResponse | null>(null)
const error = ref('')
const sending = ref(false)

async function send() {
  if (!message.value.trim() || sending.value) return
  error.value = ''
  result.value = null
  sending.value = true
  try {
    result.value = await api.echo({ message: message.value })
  } catch (e) {
    error.value =
      e instanceof ApiError && e.status === 422
        ? 'The backend rejected that message. Enter 1–500 characters.'
        : 'The request failed. Check that the backend is running.'
  } finally {
    sending.value = false
  }
}
</script>

<template>
  <StackLayout class="form">
    <Label class="label" text="Message" />
    <TextField
      v-model="message"
      class="input"
      hint="Type something"
      maxLength="500"
      returnKeyType="send"
      @returnPress="send"
    />
    <Button
      class="btn"
      :text="sending ? 'Sending…' : 'Send to backend'"
      :isEnabled="!sending && message.trim().length > 0"
      @tap="send"
    />
    <Label
      v-if="result"
      class="body"
      textWrap="true"
      :text="`Backend replied “${result.message}” (${result.length} characters).`"
    />
    <Label v-if="error" class="body error" textWrap="true" :text="error" />
  </StackLayout>
</template>
