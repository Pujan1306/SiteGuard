import type { BadgeKind, ClassInfo, Detection, Tone } from './types'

const BADGE_BASE = 'inline-flex items-center rounded-full border px-3 py-1 text-xs font-medium'

const BADGE_STYLES: Record<BadgeKind, string> = {
  '': 'border-sky-200 bg-sky-50 text-sky-700',
  ok: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  live: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  bad: 'border-rose-200 bg-rose-50 text-rose-700',
}

const TONES: Record<Tone, { tag: string; bar: string }> = {
  safe: { tag: 'border-emerald-200 bg-emerald-50 text-emerald-700', bar: 'bg-emerald-500' },
  bad: { tag: 'border-rose-200 bg-rose-50 text-rose-700', bar: 'bg-rose-500' },
  neutral: { tag: 'border-sky-200 bg-sky-50 text-sky-700', bar: 'bg-sky-500' },
}

const ENTITIES: Record<string, string> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
}

export const byId = <T extends HTMLElement>(id: string): T =>
  document.getElementById(id) as T

const escapeHtml = (text: string): string => text.replace(/[&<>"']/g, (char) => ENTITIES[char])

const toneOf = (label: string): Tone =>
  label.startsWith('no_') ? 'bad' : ['Person', 'forklift'].includes(label) ? 'neutral' : 'safe'

export function formatSize(bytes: number): string {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${(bytes / 1024).toFixed(1)} KB`
}

export function setBadge(text: string, kind: BadgeKind = ''): void {
  const badge = byId('badge')
  badge.textContent = text
  badge.className = `${BADGE_BASE} ${BADGE_STYLES[kind]}`
}

export function setStatus(text: string, dotClass: string): void {
  byId('statusText').textContent = text
  byId('statusDot').className = `size-2 rounded-full ${dotClass}`
}

export function renderLegend(classes: ClassInfo[]): void {
  byId('classCount').textContent = `${classes.length} classes`
  byId('legend').innerHTML = classes
    .map((item) => {
      const tone = toneOf(item.name)
      return `<span class="rounded-full border px-2.5 py-1 text-xs font-medium ${TONES[tone].tag}">${escapeHtml(item.name)}</span>`
    })
    .join('')
}

export function showStats(rows: [string, string | number][]): void {
  const stats = byId('stats')
  stats.hidden = false
  stats.innerHTML = rows
    .map(
      ([label, value]) =>
        `<div class="rounded-xl border border-sky-100 bg-sky-50/60 px-3 py-2.5">
          <span class="block text-[11px] font-semibold uppercase tracking-wider text-slate-500">${label}</span>
          <strong class="mt-0.5 block text-lg font-semibold text-slate-900">${escapeHtml(String(value))}</strong>
        </div>`,
    )
    .join('')
}

export function showNotice(message: string, error = false): void {
  const details = byId('details')
  details.hidden = false
  details.innerHTML = `<p class="text-sm ${error ? 'font-medium text-rose-600' : 'text-slate-500'}">${escapeHtml(message)}</p>`
}

export function showDetections(detections: Detection[]): void {
  if (!detections.length) {
    showNotice('No objects passed the confidence threshold.')
    return
  }

  const rows = [...detections]
    .sort((a, b) => b.confidence - a.confidence)
    .map((item) => {
      const percent = Math.round(item.confidence * 100)
      const bar = TONES[toneOf(item.label)].bar
      return `<li class="grid grid-cols-[100px_1fr_40px] items-center gap-2.5 text-sm">
        <span class="truncate font-medium text-slate-700">${escapeHtml(item.label)}</span>
        <span class="h-2 overflow-hidden rounded-full bg-sky-100">
          <span class="block h-full rounded-full ${bar}" style="width:${percent}%"></span>
        </span>
        <b class="text-right text-xs font-semibold tabular-nums text-slate-500">${percent}%</b>
      </li>`
    })
    .join('')

  byId('details').hidden = false
  byId('details').innerHTML = `<ul class="grid gap-2">${rows}</ul>`
}

export function resetOutput(): void {
  const media = byId<HTMLImageElement>('media')
  media.hidden = true
  media.removeAttribute('src')
  byId('placeholder').hidden = false
  byId('stats').hidden = true
  byId('details').hidden = true
  byId('stats').innerHTML = ''
  byId('details').innerHTML = ''
}

export function showError(message: string): void {
  setBadge('Something went wrong', 'bad')
  showNotice(message, true)
}
