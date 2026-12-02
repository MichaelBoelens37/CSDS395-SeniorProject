import { fileURLToPath, URL } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

// The website version of the app. It shares the API client and types with the
// NativeScript app in ../frontend (imported as @app/...), so there is one copy of
// every request and response shape.
//
// Dev (`npm run dev`): requests to /api are forwarded to the backend on
// localhost:8000, so no CORS setup is needed and a phone on the same Wi-Fi can use
// http://<laptop-ip>:5173 too.
// Build: VITE_API_URL is the hosted backend; BASE_PATH is the GitHub Pages folder
// (/<repo-name>/). The deploy workflow sets both.
const backend = { '/api': 'http://localhost:8000' }

export default defineConfig({
  plugins: [vue()],
  base: process.env.BASE_PATH ?? '/',
  resolve: {
    alias: { '@app': fileURLToPath(new URL('../frontend/app', import.meta.url)) },
  },
  server: {
    host: true,
    port: 5173,
    proxy: backend,
    // Allow serving the shared files in ../frontend/app.
    fs: { allow: ['..'] },
  },
  preview: { proxy: backend },
})
