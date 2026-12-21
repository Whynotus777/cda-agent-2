import defaultBenchmark from './data/defaultBenchmark.json'
import type { DataSource, RunControls, StudioRun } from './types'

const API_BASE = import.meta.env.VITE_API_BASE ?? ''

export const FALLBACK_RUN = defaultBenchmark as StudioRun

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(detail || `Request failed (${response.status})`)
  }
  return (await response.json()) as T
}

export async function fetchHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/api/health`, { method: 'GET' })
    return response.ok
  } catch {
    return false
  }
}

export async function loadDefaultBenchmark(): Promise<{ run: StudioRun; source: DataSource }> {
  try {
    const response = await fetch(`${API_BASE}/api/benchmarks/default`)
    const run = await readJson<StudioRun>(response)
    return { run, source: 'live' }
  } catch {
    return { run: FALLBACK_RUN, source: 'fallback' }
  }
}

export async function runOptimization(
  controls: RunControls,
): Promise<{ run: StudioRun; source: DataSource }> {
  try {
    const response = await fetch(`${API_BASE}/api/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        seed: controls.seed,
        episodes: controls.episodes,
        eval_episodes: 8,
        max_steps: 24,
        weights: {
          area: controls.area,
          power: controls.power,
          delay: controls.delay,
        },
      }),
    })
    const run = await readJson<StudioRun>(response)
    return { run, source: 'live' }
  } catch (error) {
    if (controls.seed === 42 && controls.episodes === 30) {
      return { run: FALLBACK_RUN, source: 'fallback' }
    }
    throw error instanceof Error
      ? error
      : new Error('Studio API is unavailable and no matching offline benchmark exists for these controls.')
  }
}

export function formatNumber(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—'
  }
  return value.toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  })
}

export function formatDelta(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—'
  }
  const sign = value > 0 ? '+' : ''
  return `${sign}${value.toFixed(digits)}`
}
