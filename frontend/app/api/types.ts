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
  image_base64: string
}

export interface DetectVideoRequest {
  filename: string
  video_base64: string
}

export interface Detection {
  label: 'face' | 'person'
  confidence: number
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface DetectResponse {
  width: number
  height: number
  detections: Detection[]
  latency_ms: number
}

export interface VideoFrameDetection extends DetectResponse {
  timestamp_ms: number
}

export interface DetectVideoResponse {
  duration_seconds: number
  frames: VideoFrameDetection[]
  latency_ms: number
}
