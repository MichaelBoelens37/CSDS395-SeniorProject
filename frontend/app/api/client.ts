// Pure TypeScript: no @nativescript/core imports, so it can be unit-tested in Node.
import type {
  DetectRequest,
  DetectResponse,
  DetectVideoRequest,
  DetectVideoResponse,
  EchoRequest,
  EchoResponse,
  HealthResponse,
} from './types'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export function createApi(baseUrl: string) {
  const base = baseUrl.replace(/\/$/, '')

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const res = await fetch(`${base}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...init.headers },
    })
    if (!res.ok) {
      let message = `Request to ${path} failed with status ${res.status}`
      try {
        const body: unknown = await res.json()
        if (
          typeof body === 'object' &&
          body !== null &&
          'detail' in body &&
          typeof body.detail === 'string'
        ) {
          message = body.detail
        }
      } catch (error) {
        if (!(error instanceof SyntaxError)) {
          throw error
        }
      }
      throw new ApiError(res.status, message)
    }
    return (await res.json()) as T
  }

  // One small function per endpoint keeps components free of URLs and fetch details.
  return {
    baseUrl: base,
    health: () => request<HealthResponse>('/api/health'),
    echo: (body: EchoRequest) =>
      request<EchoResponse>('/api/echo', { method: 'POST', body: JSON.stringify(body) }),
    detect: (body: DetectRequest) =>
      request<DetectResponse>('/api/detect', { method: 'POST', body: JSON.stringify(body) }),
    detectVideo: (body: DetectVideoRequest) =>
      request<DetectVideoResponse>('/api/detect/video', {
        method: 'POST',
        body: JSON.stringify(body),
      }),
  }
}

export type Api = ReturnType<typeof createApi>
