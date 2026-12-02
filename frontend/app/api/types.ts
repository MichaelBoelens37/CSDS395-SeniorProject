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
  // False if the result could not be saved to the database.
  saved_to_database: boolean
}

// Same fields as DetectRequest.
export type AnalyzeRequest = DetectRequest

export interface RegionResult {
  // head, torso / clothing, arms, legs or background
  region: string
  confidence_when_covered: number
  // Positive = covering this region lowered YOLO's confidence (YOLO relies on it).
  drop: number
}

export interface PatternResult {
  pattern: string
  confidence_after: number
  // Positive = the pattern helped hide the person.
  drop: number
  still_detected: boolean
  // The photo with this pattern on the clothing, as a base64 JPEG.
  image_base64: string
}

export interface AnalyzeResponse {
  frame_id: string
  person_detected: boolean
  // YOLO's confidence for the most confident person, 0 if there is none.
  confidence: number
  // Confidence needed to count as "detected".
  threshold: number
  person: PersonDetection | null
  image_width: number
  image_height: number
  most_important_region: string | null
  // Biggest drop first.
  regions: RegionResult[]
  // Most effective pattern (lowest confidence) first.
  patterns: PatternResult[]
  best_pattern: string | null
  // The photo with the areas YOLO relies on tinted red, as a base64 JPEG.
  heatmap_base64: string | null
  model: string
  inference_ms: number
  saved_to_database: boolean
}
