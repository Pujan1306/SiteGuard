import type { HealthResponse, ImageResult, VideoInfo } from './types'

async function postForm<T>(url: string, form: FormData): Promise<T> {
  const response = await fetch(url, { method: 'POST', body: form })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.detail || 'Request failed')
  return data as T
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch('/api/health')
  if (!response.ok) throw new Error('Backend offline')
  return response.json()
}

export function predictImage(file: File, conf: string): Promise<ImageResult> {
  const form = new FormData()
  form.append('file', file)
  form.append('conf', conf)
  return postForm<ImageResult>('/api/predict/image', form)
}

export function uploadVideo(file: File): Promise<VideoInfo> {
  const form = new FormData()
  form.append('file', file)
  return postForm<VideoInfo>('/api/video', form)
}
