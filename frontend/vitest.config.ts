import { defineConfig } from 'vitest/config'

// Unit tests run in plain Node, so they can only import code that does not
// depend on @nativescript/core (e.g. app/api/client.ts). UI is tested on a device.
export default defineConfig({
  test: {
    include: ['app/**/*.spec.ts'],
    environment: 'node',
  },
})
