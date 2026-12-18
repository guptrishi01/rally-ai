import { ApiError } from '../api'

/**
 * Footage review for a practice session (experimental): the laptop-only
 * routes in webapp/practice_review.py, and the document
 * outputs/practice_review.py builds. Nothing here is ever a ball speed.
 */

export type Provenance = 'measured' | 'interpolated' | 'inferred' | 'user_entered'

export interface Spread {
  n: number
  median: number | null
  mean: number | null
  iqr: number | null
  cv: number | null
}

/** Columnar hits: one entry per hit in each list. */
export interface ReviewHits {
  t: number[]
  xy: ([number, number] | null)[]
  provenance: Provenance[]
  stroke: string[]
  stroke_name: (string | null)[]
  stroke_provenance: (string | null)[]
  side: (string | null)[]
  rally: (number | null)[]
}

/** Columnar wall impacts (staged wall rebounds that have a position). */
export interface ReviewImpacts {
  t: number[]
  xy: [number, number][]
  provenance: Provenance[]
  uncertainty: number[]
  hit: (number | null)[]
  stroke: string[]
  stroke_name: (string | null)[]
  side: (string | null)[]
  wall_m: ([number, number] | null)[]
}

/** The running statistics after each hit (row i = after hit i). */
export interface ReviewRunning {
  rallies: number[]
  rally: (number | null)[]
  rally_hits: number[]
  longest: number[]
  provenance: Record<string, number[]>
  strokes: Record<string, number[]>
  sides: Record<string, number[]>
  tempo: Record<'n' | 'median' | 'mean' | 'iqr' | 'cv', (number | null)[]>
}

export interface ReviewRally {
  index: number
  start: number
  end: number
  hits: number
}

export interface SkeletonInfo {
  available: boolean
  model?: string
  keyframes?: number
  pose_hz?: number
  scope?: string
  spans?: [number, number][]
  runs?: number
  found?: number
  no_player_box?: number
  min_keypoint_confidence?: number
  max_gap_seconds?: number
  limbs?: [number, number][]
}

export interface SkeletonJob {
  state: 'none' | 'running' | 'done' | 'failed'
  progress: { stage: string; percent: number; message: string } | null
  error: string | null
  options?: { scope?: string; pose_hz?: number }
}

export interface WallInfo {
  space: 'image' | 'metres'
  calibrated: boolean
  note: string
  marks_problem: string | null
  fit?: string | null
  residual_m?: number | null
  rectangle_m?: [number, number][] | null
}

export interface ReviewSummary {
  hits: number
  hits_by_provenance: Record<string, number>
  rallies: number
  longest: number
  strokes: Record<string, number>
  sides: Record<string, number>
  tempo_seconds: Spread | null
}

export interface ReviewDocument {
  schema: string
  schema_version: string
  experimental: true
  session_id: string
  video_url: string
  video_name: string | null
  frame_size: [number, number] | null
  fps: number | null
  range: [number, number]
  tracks: boolean
  rallies: ReviewRally[]
  active_seconds_total: number
  hits: ReviewHits
  running: ReviewRunning
  wall_times: number[]
  impacts: ReviewImpacts
  impact_counts: {
    hits: number
    wall_rebounds: number
    with_position: number
    linked_to_a_hit: number
    hits_with_an_impact: number
    by_provenance: Record<string, number>
  }
  wall: WallInfo
  skeleton: SkeletonInfo
  skeleton_job: SkeletonJob
  summary: ReviewSummary
  stroke_share: Record<string, number>
  not_measured: string[]
  payload_note: string
}

export interface ReviewWindow {
  start: number
  end: number
  ball: { t: number[]; xy: [number, number][]; seen: boolean[] }
  /** kp: 34 ints per frame (x0, y0, x1, y1, ...); c: 17 confidence percents. */
  pose: { t: number[]; kp: number[][]; c: number[][] }
}

export interface WallMarks {
  corners: [number, number][]
  width_m: number
  height_m: number
  bottom_m: number
  image_size: [number, number]
}

export async function call<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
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

const base = (id: string) => `/api/practice/${encodeURIComponent(id)}/review`

export const reviewApi = {
  document: (id: string) => call<ReviewDocument>(base(id)),
  window: (id: string, start: number, end: number) =>
    call<ReviewWindow>(`${base(id)}/window?start=${start}&end=${end}`),
  skeleton: (id: string, scope: 'rallies' | 'all') =>
    call<SkeletonJob>(`${base(id)}/skeleton`, 'POST', { scope }),
  saveWallMarks: (id: string, marks: WallMarks) =>
    call<ReviewDocument>(`${base(id)}/wall-marks`, 'PUT', marks),
  removeWallMarks: (id: string) => call<ReviewDocument>(`${base(id)}/wall-marks`, 'DELETE'),
}
