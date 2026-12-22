export interface ClassInfo {
  id: number
  name: string
}

export interface HealthResponse {
  status: string
  model: string
  device: string
  classes: ClassInfo[]
}

export interface Detection {
  class_id: number
  label: string
  confidence: number
  box: number[]
}

export interface ImageResult {
  filename: string | null
  width: number
  height: number
  count: number
  detections: Detection[]
  image: string
}

export interface VideoInfo {
  id: string
  filename: string | null
  width: number
  height: number
  fps: number
  frames: number
  stream_url: string
}

export type Tone = 'safe' | 'bad' | 'neutral'
export type BadgeKind = '' | 'ok' | 'live' | 'bad'
export type MediaKind = 'image' | 'video'
