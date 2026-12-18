import { call } from '../practice/reviewApi'

/**
 * Footage review for a staged, tracked match (experimental): the laptop-only
 * routes in webapp/match_review.py and the document outputs/match_review.py
 * builds. A point's `winner` is set only when a person or the footage check
 * confirmed it; a physics landing estimate is `landing`, never `bounce`. No
 * speed travels.
 */

export type StrokeGroup = 'serve' | 'forehand' | 'backhand' | 'volley' | 'overhead' | 'unknown'
export const STROKE_GROUPS: StrokeGroup[] = ['serve', 'forehand', 'backhand', 'volley', 'overhead', 'unknown']

export interface MatchPoints {
  id: string[]
  set: number[]
  game: number[]
  start: (number | null)[]
  end: (number | null)[]
  server: ('host' | 'guest')[]
  first_serve_in: (boolean | null)[]
  second_serve_in: (boolean | null)[]
  rally_length: (number | null)[]
  winner: (boolean | null)[]
  status: string[]
}

export interface MatchShots {
  id: string[]
  t: (number | null)[]
  point: number[]
  role: string[]
  host: (boolean | null)[]
  shot_type: (string | null)[]
  stroke: (string | null)[]
  stroke_group: StrokeGroup[]
  stroke_provenance: (string | null)[]
  result: (string | null)[]
  result_provenance: (string | null)[]
  correction: (string | null)[]
  bounce: ([number, number] | null)[]
  bounce_provenance: (string | null)[]
  landing: ([number, number] | null)[]
}

export interface MatchStatsNow {
  points_started: number
  /** Points with no start time recorded: in no running figure. */
  points_no_time: number
  current_point: string | null
  shots: number
  rally_shots: number
  strokes: Record<StrokeGroup, number>
  serve: { first_in: number; first_out: number; first_unknown: number }
  confirmed: { won: number; lost: number; awaiting: number }
  bounces: { seen: number; estimated: number }
}

export interface MatchReviewDocument {
  schema: string
  experimental: true
  json_filename: string
  video_available: boolean
  video_problem: string | null
  video: {
    url: string
    name: string | null
    duration: number | null
    start_time: number | null
    fps: number | null
    width: number | null
    height: number | null
  }
  players: { host: string; guest: string }
  calibration: { homography: number[][]; image_size: [number, number] | null } | null
  points: MatchPoints
  shots: MatchShots
  review_summary: Record<string, number>
  counts: {
    points: number
    shots: number
    between_points: number
    seen_bounces: number
    estimated_landings: number
    corrected_shots: number
  }
  notes: string[]
  not_measured: string[]
  summary: MatchStatsNow
}

export const matchReviewApi = {
  document: (file: string) =>
    call<MatchReviewDocument>(`/api/pending/${encodeURIComponent(file)}/footage-review`),
}
