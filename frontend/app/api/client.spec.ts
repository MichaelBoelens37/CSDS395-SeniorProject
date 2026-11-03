import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, createApi } from './client'

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn().mockResolvedValue({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  })
  vi.stubGlobal('fetch', fn)
  return fn
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('api client', () => {
  const api = createApi('http://example.test:8000/')

  it('strips a trailing slash from the base URL', () => {
    expect(api.baseUrl).toBe('http://example.test:8000')
  })

  it('parses a successful health response', async () => {
    const fetchMock = mockFetch(200, { status: 'ok', app: 'Capstone API' })
    await expect(api.health()).resolves.toEqual({ status: 'ok', app: 'Capstone API' })
    expect(fetchMock.mock.calls[0][0]).toBe('http://example.test:8000/api/health')
  })

  it('sends echo as a JSON POST', async () => {
    const fetchMock = mockFetch(200, { message: 'hi', length: 2 })
    await api.echo({ message: 'hi' })
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/echo')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ message: 'hi' })
  })

  it('sends an encoded camera frame and parses detections', async () => {
    const body = {
      width: 640,
      height: 480,
      detections: [{ label: 'face', confidence: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 }],
      latency_ms: 52.3,
    }
    const fetchMock = mockFetch(200, body)
    await expect(api.detect({ image_base64: 'jpeg-data' })).resolves.toEqual(body)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/detect')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ image_base64: 'jpeg-data' })
  })

  it('sends an encoded video and parses sampled frame detections', async () => {
    const body = {
      duration_seconds: 4,
      frames: [
        {
          timestamp_ms: 0,
          width: 640,
          height: 480,
          detections: [],
          latency_ms: 52.3,
        },
      ],
      latency_ms: 52.3,
    }
    const fetchMock = mockFetch(200, body)
    await expect(
      api.detectVideo({ filename: 'clip.mp4', video_base64: 'video-data' }),
    ).resolves.toEqual(body)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/detect/video')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({
      filename: 'clip.mp4',
      video_base64: 'video-data',
    })
  })

  it('throws ApiError with the status on a non-2xx response', async () => {
    mockFetch(422, { detail: 'bad input' })
    const err = await api.echo({ message: '' }).catch((e) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(422)
    expect(err.message).toBe('bad input')
  })
})
