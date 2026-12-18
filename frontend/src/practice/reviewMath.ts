import type { ReviewDocument, ReviewWindow, Spread } from './reviewApi'

/**
 * Pure helpers for the footage-review page: the running statistics at a
 * moment (the browser's mirror of outputs/practice_review.py `stats_at`),
 * where the skeleton is at a moment (the burned-in overlay's interpolation
 * rule), and the picture-to-canvas mapping.
 */

export const PROVENANCES = ['measured', 'interpolated', 'inferred', 'user_entered'] as const

export interface StatsNow {
  hits: number
  hitsByProvenance: Record<string, number>
  rallies: number
  longest: number
  currentRally: number | null
  currentRallyHits: number
  strokes: Record<string, number>
  sides: Record<string, number>
  tempo: Spread | null
  activeSeconds: number
  wallRebounds: number
  impacts: number
}

/** Index of the last entry <= t in an ascending list (-1 when none). */
export function lastAtOrBefore(times: number[], t: number): number {
  let lo = 0
  let hi = times.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (times[mid] <= t) lo = mid + 1
    else hi = mid
  }
  return lo - 1
}

/** The running statistics at `t`, exactly as `stats_at` in outputs/practice_review.py. */
export function statsAt(doc: ReviewDocument, t: number): StatsNow {
  const running = doc.running
  const row = lastAtOrBefore(doc.hits.t, t)
  let active = 0
  for (const r of doc.rallies) active += Math.min(Math.max(t - r.start, 0), r.end - r.start)
  const pick = (block: Record<string, number[]>) => {
    const out: Record<string, number> = {}
    for (const key of Object.keys(block)) out[key] = row < 0 ? 0 : block[key][row]
    return out
  }
  const wallRebounds = lastAtOrBefore(doc.wall_times, t) + 1
  const impacts = lastAtOrBefore(doc.impacts.t, t) + 1
  if (row < 0) {
    return {
      hits: 0,
      hitsByProvenance: pick(running.provenance),
      rallies: 0,
      longest: 0,
      currentRally: null,
      currentRallyHits: 0,
      strokes: pick(running.strokes),
      sides: pick(running.sides),
      tempo: null,
      activeSeconds: active,
      wallRebounds,
      impacts,
    }
  }
  const rally = running.rally[row]
  const inside = rally !== null && t <= doc.rallies[rally].end
  const n = running.tempo.n[row] ?? 0
  return {
    hits: row + 1,
    hitsByProvenance: pick(running.provenance),
    rallies: running.rallies[row],
    longest: running.longest[row],
    currentRally: inside ? rally : null,
    currentRallyHits: inside ? running.rally_hits[row] : 0,
    strokes: pick(running.strokes),
    sides: pick(running.sides),
    tempo: n
      ? {
          n,
          median: running.tempo.median[row],
          mean: running.tempo.mean[row],
          iqr: running.tempo.iqr[row],
          cv: running.tempo.cv[row],
        }
      : null,
    activeSeconds: active,
    wallRebounds,
    impacts,
  }
}

export interface Skeleton {
  /** 17 joints, processed-frame pixels; null where not drawn. */
  joints: ([number, number] | null)[]
  provenance: 'measured' | 'interpolated'
}

/**
 * The skeleton at `t` from a window's pose frames, by the burned-in
 * overlay's rule: a pose frame within half a video frame of `t` is drawn as
 * measured; between two pose frames at most `maxGap` apart, a joint both
 * found is interpolated; anything else is not drawn. A pose frame where the
 * model found nobody (every confidence 0) is never bridged across.
 */
export function skeletonAt(
  pose: ReviewWindow['pose'],
  t: number,
  halfFrame: number,
  floor: number,
  maxGap: number,
): Skeleton | null {
  const times = pose.t
  if (!times.length) return null
  const a = lastAtOrBefore(times, t)
  const b = a + 1
  const sure = (i: number, j: number) => pose.c[i][j] >= floor * 100
  const own = (i: number): Skeleton | null => {
    const joints = Array.from({ length: 17 }, (_, j) =>
      sure(i, j) ? ([pose.kp[i][2 * j], pose.kp[i][2 * j + 1]] as [number, number]) : null,
    )
    return joints.some(Boolean) ? { joints, provenance: 'measured' } : null
  }
  if (a >= 0 && t - times[a] <= halfFrame) return own(a)
  if (b < times.length && times[b] - t <= halfFrame) return own(b)
  if (a < 0 || b >= times.length || times[b] - times[a] > maxGap) return null
  const share = (t - times[a]) / (times[b] - times[a])
  const joints = Array.from({ length: 17 }, (_, j) => {
    if (!sure(a, j) || !sure(b, j)) return null
    const x0 = pose.kp[a][2 * j]
    const y0 = pose.kp[a][2 * j + 1]
    return [
      x0 + (pose.kp[b][2 * j] - x0) * share,
      y0 + (pose.kp[b][2 * j + 1] - y0) * share,
    ] as [number, number]
  })
  return joints.some(Boolean) ? { joints, provenance: 'interpolated' } : null
}

export interface Fit {
  /** Canvas pixels per processed-frame pixel. */
  scale: number
  offsetX: number
  offsetY: number
  /** The displayed picture's size, canvas pixels. */
  width: number
  height: number
}

/** Where the picture sits inside a box (object-fit: contain), for a processed frame size. */
export function fitPicture(
  boxWidth: number,
  boxHeight: number,
  videoWidth: number,
  videoHeight: number,
  frameWidth: number,
): Fit {
  const k = Math.min(boxWidth / videoWidth, boxHeight / videoHeight)
  const width = videoWidth * k
  const height = videoHeight * k
  return {
    scale: width / frameWidth,
    offsetX: (boxWidth - width) / 2,
    offsetY: (boxHeight - height) / 2,
    width,
    height,
  }
}

/** A duration as m:ss. */
export function clock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds))
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** Shapes per stroke group; unknown and no-hit are drawn grey. */
export const STROKE_SHAPES: Record<string, 'circle' | 'square' | 'triangle' | 'diamond' | 'ring'> =
  {
    forehand: 'circle',
    backhand: 'square',
    volley: 'triangle',
    overhead: 'diamond',
    unknown: 'ring',
    'no hit': 'ring',
  }

/** A smoothed density over points on a grid (Gaussian kernel), max-normalised. */
export function density(
  points: [number, number][],
  width: number,
  height: number,
  columns: number,
  bandwidth: number,
): { rows: number; columns: number; values: number[] } {
  const rows = Math.max(1, Math.round((columns * height) / width))
  const values = new Array(rows * columns).fill(0)
  const cw = width / columns
  const ch = height / rows
  const two = 2 * bandwidth * bandwidth
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++) {
      const x = (c + 0.5) * cw
      const y = (r + 0.5) * ch
      let sum = 0
      for (const [px, py] of points) {
        const dx = px - x
        const dy = py - y
        sum += Math.exp(-(dx * dx + dy * dy) / two)
      }
      values[r * columns + c] = sum
    }
  }
  const top = Math.max(...values, 0)
  return { rows, columns, values: top > 0 ? values.map((v) => v / top) : values }
}
