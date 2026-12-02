// Pure TypeScript: no @nativescript/core imports, so it can be unit-tested in Node.
// The website (web/) imports this file too, so keep it free of NativeScript code.
import type {
  AnalyzeRequest,
  AnalyzeResponse,
  DetectRequest,
  DetectResponse,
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

// The backend could not be reached at all (wrong address, blocked network, timeout).
export class NetworkError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'NetworkError'
  }
}

// Long enough for the first detection, which loads the YOLO model.
const DEFAULT_TIMEOUT_MS = 30_000
// Pattern analysis runs YOLO dozens of times (~20s on a laptop), plus model
// loading on the first call.
export const ANALYZE_TIMEOUT_MS = 120_000

export function createApi(
  baseUrl: string,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  analyzeTimeoutMs = ANALYZE_TIMEOUT_MS,
) {
  const base = baseUrl.replace(/\/$/, '')

  async function send(path: string, init: RequestInit, timeoutMs: number): Promise<Response> {
    const unreachable = `Could not reach the backend at ${base}. Is uvicorn running, and can this device reach that address?`
    let timer: ReturnType<typeof setTimeout> | undefined
    // A plain race rather than AbortController, which NativeScript doesn't provide.
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(
        () => reject(new NetworkError(`${unreachable} (no answer after ${timeoutMs / 1000}s)`)),
        timeoutMs,
      )
    })
    try {
      return await Promise.race([fetch(`${base}${path}`, init), timeout])
    } catch (error) {
      if (error instanceof NetworkError) throw error
      // fetch rejects with a TypeError when the server can't be reached.
      throw new NetworkError(unreachable)
    } finally {
      clearTimeout(timer)
    }
  }

  async function request<T>(path: string, init: RequestInit = {}, timeout = timeoutMs): Promise<T> {
    const res = await send(
      path,
      {
        ...init,
        headers: { 'Content-Type': 'application/json', ...init.headers },
      },
      timeout,
    )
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
    analyze: (body: AnalyzeRequest) =>
      request<AnalyzeResponse>(
        '/api/analyze',
        { method: 'POST', body: JSON.stringify(body) },
        analyzeTimeoutMs,
      ),
  }
}

export type Api = ReturnType<typeof createApi>
