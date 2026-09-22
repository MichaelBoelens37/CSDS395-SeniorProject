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
