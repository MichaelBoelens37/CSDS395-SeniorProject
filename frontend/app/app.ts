import { createApp } from 'nativescript-vue'
import Home from './views/Home.vue'

// Home.vue owns the root <Frame>. Other pages are opened with $navigateTo.
createApp(Home).start()
