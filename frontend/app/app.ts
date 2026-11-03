import { createApp, registerElement } from 'nativescript-vue'
import { CameraPlus } from '@nstudio/nativescript-camera-plus'
import App from './App.vue'
import './app.css'

registerElement('CameraPlus', () => CameraPlus)

createApp(App).start()
