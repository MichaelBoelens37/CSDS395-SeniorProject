import { isAndroid } from '@nativescript/core'
import { createApi } from './client'

// Where the FastAPI backend lives, as seen from the device:
// - Android emulator: 10.0.2.2 is the emulator's alias for your computer's localhost.
// - iOS simulator: shares your Mac's network, so localhost works.
// - Physical phone: pass your computer's LAN IP at build time:
//     ns run android --env.apiUrl=http://192.168.1.25:8000
function resolveBaseUrl(): string {
  if (__API_URL__) return __API_URL__
  return isAndroid ? 'http://10.0.2.2:8000' : 'http://localhost:8000'
}

export const api = createApi(resolveBaseUrl())
export { ApiError, NetworkError } from './client'
export type * from './types'
