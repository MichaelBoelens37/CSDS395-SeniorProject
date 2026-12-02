import { createApi } from '@app/api/client'

// The hosted backend, baked in at build time (see .github/workflows/deploy-web.yml).
// In `npm run dev` it's unset and requests go to this page's own server, which
// forwards /api to the backend on localhost:8000 (vite.config.ts).
const configured = import.meta.env.VITE_API_URL as string | undefined

export const api = createApi(configured || window.location.origin)
export { ApiError, NetworkError } from '@app/api/client'
export type * from '@app/api/types'
