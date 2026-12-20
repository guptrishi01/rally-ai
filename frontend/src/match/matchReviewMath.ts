import type { MatchReviewDocument, MatchStatsNow, StrokeGroup } from './matchReviewApi'
import { STROKE_GROUPS } from './matchReviewApi'

/**
 * The running figures at a moment, mirroring outputs/match_review.py's
 * `stats_at` (the behaviour check holds the page to the Python values).
 */
export function matchStatsAt(doc: MatchReviewDocument, t: number): MatchStatsNow {
  const p = doc.points
  const s = doc.shots
  let started = 0
  let noTime = 0
  let current: number | null = null
  const serve = { first_in: 0, first_out: 0, first_unknown: 0 }
  const confirmed = { won: 0, lost: 0, awaiting: 0 }
  for (let i = 0; i < p.id.length; i++) {
    const end = p.end[i]
    const start = p.start[i]
    if (start === null || start === undefined) {
      // No start time recorded: it cannot be placed on the recording, so it
      // is in no running figure (never counted from 0:00).
      noTime++
      continue
    }
    if (start <= t) {
      started++
      if (p.server[i] === 'host') {
        const fs = p.first_serve_in[i]
        if (fs === true) serve.first_in++
        else if (fs === false) serve.first_out++
        else serve.first_unknown++
      }
      if (current === null && t <= (end || start)) current = i
    }
    if (end !== null && end <= t) {
      const w = p.winner[i]
      if (w === true) confirmed.won++
      else if (w === false) confirmed.lost++
      else confirmed.awaiting++
    }
  }
  const strokes = Object.fromEntries(STROKE_GROUPS.map((g) => [g, 0])) as Record<StrokeGroup, number>
  let shots = 0
  let rally = 0
  let seen = 0
  let estimated = 0
  for (let i = 0; i < s.id.length; i++) {
    const at = s.t[i]
    if (s.point[i] < 0 || at === null || at > t) continue
    shots++
    if (s.host[i]) strokes[s.stroke_group[i]]++
    if (current !== null && s.point[i] === current && s.role[i] === 'rally') rally++
    if (s.bounce[i]) seen++
    if (s.landing[i]) estimated++
  }
  return {
    points_started: started,
    points_no_time: noTime,
    current_point: current === null ? null : p.id[current],
    shots,
    rally_shots: rally,
    strokes,
    serve,
    confirmed,
    bounces: { seen, estimated },
  }
}

/**
 * The index of the latest shot of a point hit at or before `t`, -1 for none.
 * A plain scan: shot times are not guaranteed to be in order (a shot with no
 * time, or one added in review, sits out of place), so a binary search can
 * land on the wrong shot. A later row wins a tie.
 */
export function lastShotAtOrBefore(times: (number | null)[], point: number[], t: number): number {
  let best = -1
  let bestTime = -Infinity
  for (let i = 0; i < times.length; i++) {
    const at = times[i]
    if (at === null || at === undefined || point[i] < 0 || at > t) continue
    if (at >= bestTime) {
      best = i
      bestTime = at
    }
  }
  return best
}

/** A court position in the calibration picture's pixels, or null behind the camera. */
export function project(h: number[][], x: number, y: number): [number, number] | null {
  const w = h[2][0] * x + h[2][1] * y + h[2][2]
  if (w <= 1e-9) return null
  return [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w]
}

/** Words for how a value was obtained, with the one visual rule's marks. */
export function provenanceText(value: string | null, provenance: string | null): string {
  if (value === null || value === undefined || value === 'Unclear') return '?'
  if (provenance === 'inferred') return `${value} (inferred)`
  if (provenance === 'interpolated') return `~${value}`
  return value
}
