import type { PointTracking } from '../types'

/** The trace for one of the point's own shots, by shot number. */
export function traceFor(tracking: PointTracking | null, shotNumber: number) {
  return tracking?.shots.find((s) => s.part === 'point' && s.shot_number === shotNumber)
}
