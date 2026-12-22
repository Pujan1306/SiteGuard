import './style.css'
import { getHealth, predictImage, uploadVideo } from './api'
import {
  byId,
  formatSize,
  renderLegend,
  resetOutput,
  setBadge,
  setStatus,
  showDetections,
  showError,
  showNotice,
  showStats,
} from './ui'
import type { MediaKind } from './types'

const IMAGE_EXT = /\.(jpe?g|png|webp|bmp)$/i
const VIDEO_EXT = /\.(mp4|mov|avi|mkv|webm)$/i
const MAX_MB = 300

const fileInput = byId<HTMLInputElement>('file')
const confInput = byId<HTMLInputElement>('conf')
const dropZone = byId<HTMLLabelElement>('drop')
const media = byId<HTMLImageElement>('media')
const placeholder = byId('placeholder')

let file: File | null = null
let token = 0
let streamActive = false
let streamTimer: number | undefined

function kindOf(picked: File): MediaKind | null {
  if (picked.type.startsWith('video/') || VIDEO_EXT.test(picked.name)) return 'video'
  if (picked.type.startsWith('image/') || IMAGE_EXT.test(picked.name)) return 'image'
  return null
}

async function loadHealth(): Promise<void> {
  try {
    const data = await getHealth()
    setStatus(`Model ready · ${data.device.toUpperCase()}`, 'bg-emerald-500')
    renderLegend(data.classes)
  } catch {
    setStatus('Backend offline', 'bg-rose-500')
  }
}

function stopStream(message?: string): void {
  streamActive = false
  window.clearTimeout(streamTimer)
  streamTimer = undefined
  media.hidden = true
  media.removeAttribute('src')
  byId('loading').hidden = true
  if (message) {
    placeholder.hidden = false
    setBadge('Stream interrupted', 'bad')
    showNotice(message, true)
  }
}

media.addEventListener('load', () => {
  if (!streamActive) return
  window.clearTimeout(streamTimer)
  streamTimer = undefined
  byId('loading').hidden = true
  placeholder.hidden = true
  media.hidden = false
  setBadge('Live labels streaming', 'live')
})

media.addEventListener('error', () => {
  if (!streamActive) return
  stopStream('The stream stopped unexpectedly. Check the server logs and try again.')
})

async function analyze(): Promise<void> {
  const picked = file
  if (!picked) return
  const current = ++token
  const kind = kindOf(picked)
  const conf = confInput.value

  stopStream()
  resetOutput()
  byId('loading').hidden = false
  byId('loading').textContent = kind === 'video' ? 'Uploading video…' : 'Running the model…'
  setBadge('Working…')

  try {
    if (kind === 'video') {
      const info = await uploadVideo(picked)
      if (current !== token) return

      byId('loading').hidden = false
      byId('loading').textContent = 'Buffering labeled frames…'
      placeholder.hidden = true
      media.hidden = false
      setBadge('Starting stream…')
      showStats([
        ['Video size', `${info.width} × ${info.height}`],
        ['Frame rate', `${info.fps} fps`],
        ['Frames', info.frames > 0 ? info.frames : '—'],
      ])
      showNotice('Frames are labeled live as the video plays. Move the slider or pick the file again to replay.')

      streamActive = true
      streamTimer = window.setTimeout(() => {
        if (streamActive && media.naturalWidth === 0) {
          stopStream('The video stream did not start in time. Try a smaller video or check the server logs.')
        }
      }, 20000)
      media.src = `${info.stream_url}?conf=${encodeURIComponent(conf)}&t=${Date.now()}`
    } else {
      const result = await predictImage(picked, conf)
      if (current !== token) return

      byId('loading').hidden = true
      placeholder.hidden = true
      media.hidden = false
      media.src = result.image
      setBadge(`${result.count} detection${result.count === 1 ? '' : 's'}`, result.count ? 'ok' : '')
      showStats([
        ['Objects', result.count],
        ['Size', `${result.width} × ${result.height}`],
        ['Confidence ≥', conf],
      ])
      showDetections(result.detections)
    }
  } catch (error) {
    if (current !== token) return
    byId('loading').hidden = true
    showError(error instanceof Error ? error.message : 'Request failed')
  }
}

function choose(picked: File | null | undefined): void {
  if (!picked) return
  const kind = kindOf(picked)
  if (!kind) {
    setBadge('Choose an image or video file', 'bad')
    return
  }
  if (picked.size > MAX_MB * 1048576) {
    setBadge(`File is larger than ${MAX_MB} MB`, 'bad')
    return
  }

  file = picked
  byId('fileInfo').hidden = false
  byId('fileInfo').textContent = `${picked.name} · ${formatSize(picked.size)}`
  void analyze()
}

fileInput.addEventListener('change', () => {
  choose(fileInput.files?.[0])
  fileInput.value = ''
})

dropZone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault()
    fileInput.click()
  }
})

dropZone.addEventListener('dragover', (event) => {
  event.preventDefault()
  dropZone.classList.add('ring-2', 'ring-sky-400')
})

const endDrag = (event: Event): void => {
  event.preventDefault()
  dropZone.classList.remove('ring-2', 'ring-sky-400')
}

dropZone.addEventListener('dragleave', endDrag)
dropZone.addEventListener('drop', (event) => {
  endDrag(event)
  choose(event.dataTransfer?.files[0])
})

document.addEventListener('dragover', (event) => event.preventDefault())
document.addEventListener('drop', (event) => event.preventDefault())

confInput.addEventListener('input', () => {
  byId('confOut').textContent = Number(confInput.value).toFixed(2)
})
confInput.addEventListener('change', () => void analyze())

void loadHealth()
