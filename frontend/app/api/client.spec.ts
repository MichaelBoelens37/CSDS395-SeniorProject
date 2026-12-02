import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, NetworkError, createApi } from './client'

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

  it('sends an encoded image and parses detections', async () => {
    const body = {
      frame_id: 'abc123def456',
      person_detected: true,
      person_count: 1,
      inference_ms: 52,
      image_width: 640,
      image_height: 480,
      detections: [{ confidence: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 }],
      logged: true,
    }
    const fetchMock = mockFetch(200, body)
    await expect(api.detect({ image_base64: 'jpeg-data' })).resolves.toEqual(body)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/detect')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ image_base64: 'jpeg-data' })
  })

  it('sends an image for pattern analysis and parses the result', async () => {
    const body = {
      frame_id: 'abc123def456',
      person_detected: true,
      confidence: 0.86,
      threshold: 0.25,
      person: { confidence: 0.86, x1: 1, y1: 2, x2: 30, y2: 40 },
      image_width: 640,
      image_height: 480,
      most_important_region: 'legs',
      regions: [{ region: 'legs', confidence_when_covered: 0.85, drop: 0.01 }],
      patterns: [
        { pattern: 'pattern2', confidence_after: 0.69, drop: 0.17, still_detected: true, image_base64: 'jpg' },
      ],
      best_pattern: 'pattern2',
      heatmap_base64: 'heat',
      model: 'yolov8n.pt + yolov8n-pose.pt',
      inference_ms: 19000,
      saved_to_database: true,
    }
    const fetchMock = mockFetch(200, body)
    await expect(api.analyze({ image_base64: 'jpeg-data', session_id: 's1' })).resolves.toEqual(body)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/analyze')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual({ image_base64: 'jpeg-data', session_id: 's1' })
  })

  it('gives pattern analysis its own, longer timeout', async () => {
    vi.stubGlobal('fetch', vi.fn().mockReturnValue(new Promise(() => {})))
    const err = await createApi('http://example.test:8000', 10, 30)
      .analyze({ image_base64: 'jpeg-data' })
      .catch((e) => e)
    expect(err).toBeInstanceOf(NetworkError)
    expect(err.message).toContain('no answer after 0.03s')
  })

  it('throws NetworkError when the backend cannot be reached', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Network request failed')))
    const err = await api.health().catch((e) => e)
    expect(err).toBeInstanceOf(NetworkError)
    expect(err.message).toContain('http://example.test:8000')
  })

  it('throws NetworkError when the backend never answers', async () => {
    vi.stubGlobal('fetch', vi.fn().mockReturnValue(new Promise(() => {})))
    const err = await createApi('http://example.test:8000', 10)
      .health()
      .catch((e) => e)
    expect(err).toBeInstanceOf(NetworkError)
    expect(err.message).toContain('no answer after')
  })

  it('throws ApiError with the status on a non-2xx response', async () => {
    mockFetch(422, { detail: 'bad input' })
    const err = await api.echo({ message: '' }).catch((e) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(422)
    expect(err.message).toBe('bad input')
  })
})
