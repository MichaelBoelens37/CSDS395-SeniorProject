import { createApp, registerElement } from 'nativescript-vue'
import App from './App.vue'
import './app.css'

// Loaded the first time a <CameraPlus> is shown, not at startup: the plugin
// touches its native classes on import, which crashes apps that don't include
// them (like the NativeScript Preview app used by `ns preview`).
registerElement(
  'CameraPlus',
  () => require('@nstudio/nativescript-camera-plus').CameraPlus,
)
// iOS live camera with no plugin; works in the Preview app. See vision/live-camera.ts.
registerElement('LiveCamera', () => require('./vision/live-camera').LiveCamera)

createApp(App).start()
