<script setup lang="ts">
import { $navigateTo } from 'nativescript-vue'
import BackendStatus from '../components/BackendStatus.vue'
import EchoForm from '../components/EchoForm.vue'
import About from './About.vue'

function openAbout() {
  $navigateTo(About)
}
</script>

<template>
  <Frame>
    <Page>
      <ActionBar title="To Be or Not to Be (Seen)">
        <ActionItem text="About" ios.position="right" android.position="actionBar" @tap="openAbout" />
      </ActionBar>

      <ScrollView>
        <StackLayout class="page">
          <Label class="h1" text="Starter app" />
          <Label
            class="body"
            textWrap="true"
            text="NativeScript-Vue + TypeScript talking to a FastAPI backend. Replace this screen as the project takes shape."
          />

          <BackendStatus />

          <Label class="h2" text="Try a request" />
          <Label
            class="body muted"
            textWrap="true"
            text="Sends your text to POST /api/echo and shows the reply. Use it as the pattern for new endpoints."
          />
          <EchoForm />
        </StackLayout>
      </ScrollView>
    </Page>
  </Frame>
</template>
