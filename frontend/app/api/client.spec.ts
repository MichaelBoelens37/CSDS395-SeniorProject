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

  it('sends detect as a JSON POST and returns the detections', async () => {
    const reply = {
      frame_id: 'abc123',
      person_detected: true,
      person_count: 1,
      inference_ms: 40,
      image_width: 960,
      image_height: 1280,
      detections: [{ confidence: 0.9, x1: 10, y1: 20, x2: 300, y2: 1200 }],
      logged: true,
    }
    const fetchMock = mockFetch(200, reply)
    const body = { image_base64: 'aGk=', session_id: 's1', condition: 'black hoodie' }

    await expect(api.detect(body)).resolves.toEqual(reply)

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('http://example.test:8000/api/detect')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body as string)).toEqual(body)
  })

  it('throws ApiError with the status on a non-2xx response', async () => {
    mockFetch(422, { detail: 'bad input' })
    const err = await api.echo({ message: '' }).catch((e) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(422)
  })
})
