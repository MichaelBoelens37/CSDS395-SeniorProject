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
  // JPEG or PNG bytes, base64-encoded.
  image_base64: string
  session_id?: string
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
  inference_ms: number
  // Size of the image the box coordinates refer to.
  image_width: number
  image_height: number
  // Sorted by confidence, highest first.
  detections: PersonDetection[]
  logged: boolean
}
