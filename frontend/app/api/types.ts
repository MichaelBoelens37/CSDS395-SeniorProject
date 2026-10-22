// Mirror of backend/app/schemas.py. When a backend model changes, update it here too.

export interface HealthResponse {
  status: string
  app: string
}

export interface EchoRequest {
  message: string
}

export interface EchoResponse {
  message: string
  length: number
}

export interface DetectRequest {
  /** JPEG or PNG, base64-encoded. */
  image_base64: string
  /** Letters, digits, - and _ only; max 64 characters. */
  session_id?: string
  /** Free-text test condition, max 100 characters. */
  condition?: string
}

export interface PersonDetection {
  confidence: number
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface DetectResponse {
  frame_id: string
  person_detected: boolean
  person_count: number
  /** Server-side model time only; network time is not included. */
  inference_ms: number
  /** Size of the image the box coordinates refer to. */
  image_width: number
  image_height: number
  /** Highest confidence first. */
  detections: PersonDetection[]
  /** False if the server could not write the result to its CSV. */
  logged: boolean
}
