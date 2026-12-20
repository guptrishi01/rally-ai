import { ApiError } from '../api'

/**
 * The laptop-only wall-practice routes (/api/practice/*, webapp/practice_api.py).
 * A practice session is never a match: these shapes have no opponent,
 * result or score, and no ball speed anywhere.
 */

export type PracticeJobState = 'none' | 'ready' | 'running' | 'done' | 'failed' | 'interrupted'

export interface PracticeProgress {
  stage: string
  percent: number
  message: string
}

export interface PracticeJob {
  state: PracticeJobState
  progress: PracticeProgress | null
  error: string | null
  launches: number
  started_at?: number | null
  options?: Record<string, unknown>
  alive?: boolean
}

export interface Spread {
  n: number
  median: number
  mean: number
  iqr: number
  cv: number | null
}

/** The session's own numbers, for this session only (webapp/practice.py session_summary). */
export interface PracticeSummary {
  hits: number | null
  hits_by_provenance: Record<string, number> | null
  hits_confirmed_by_sound: number | null
  wall_rebounds: number | null
  ground_bounces: number | null
  rallies: number | null
  hits_per_rally: { mean?: number | null; median?: number | null; longest?: number }
  rally_lengths: number[]
  strokes: Record<string, number> | null
  sides: Record<string, number> | null
  tempo_seconds: Spread | null
  hit_to_wall_seconds: Spread | null
  position_m: { n: number; median: number[]; std: number[] } | null
  calibrated: boolean
  positions: string
  range_seconds: [number, number] | null
  video_duration: number | null
  ball_rally_coverage: number | null
  player_found: number | null
  not_measured: string[]
  notes: string[]
}

export interface PracticeSession {
  session_id: string
  kind: 'practice'
  date: string
  note: string | null
  video: string
  video_url: string
  bytes: number
  sha256: string
  received_at: string
  received_how?: string | null
  prepared_by: string
  track: PracticeJob
  render: PracticeJob
  summary: PracticeSummary | null
  summary_error: string | null
  overlay_url: string | null
  overlay_manifest: Record<string, unknown> | null
}

export interface PracticeList {
  sessions: PracticeSession[]
  /** A sentence naming the practice job running now, or null. */
  busy: string | null
}

export type RenderChoice =
  | { mode: 'longest'; rallies: number }
  | { mode: 'range'; start_minutes: number; end_minutes: number }
  | { mode: 'all' }

async function call<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const contentType = response.headers.get('content-type') ?? ''
  const data = contentType.includes('application/json') ? await response.json() : null
  if (!response.ok) throw new ApiError(data?.error ?? response.statusText, response.status)
  return data as T
}

const base = (id: string) => `/api/practice/${encodeURIComponent(id)}`

export const practiceApi = {
  list: () => call<PracticeList>('/api/practice'),
  track: (id: string, options: { minutes?: number; hand: 'right' | 'left' }) =>
    call<PracticeSession>(`${base(id)}/track`, 'POST', options),
  resume: (id: string, kind: 'track' | 'render') =>
    call<PracticeSession>(`${base(id)}/resume`, 'POST', { kind }),
  render: (id: string, choice: RenderChoice) =>
    call<PracticeSession>(`${base(id)}/render`, 'POST', choice),
  remove: (id: string) => call<{ removed: string }>(base(id), 'DELETE'),
}
