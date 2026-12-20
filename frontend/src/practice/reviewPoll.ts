/**
 * The decisions the practice footage review makes while it polls: what a
 * fresh answer replaces, where a failed load is shown, and when a failed
 * overlay window may be asked for again. Pure, so they are tested from
 * tests/webapp/test_review_poll.py with Node.
 */

/** What of a review document the overlay windows depend on. */
export interface PollDocument {
  skeleton: unknown
  skeleton_job: unknown
  frame_size: unknown
  range: unknown
  tracks: unknown
  hits: { t: unknown[] }
}

/** Overlay windows fetched under one key are still right under the same key. */
export function overlayKey(doc: PollDocument): string {
  return JSON.stringify([doc.skeleton, doc.frame_size, doc.range, doc.tracks, doc.hits.t.length])
}

export type PollStep = 'replace-and-clear' | 'replace' | 'job' | 'same'

/**
 * What a freshly loaded document changes.
 *
 * `replace-and-clear`: the overlay data changed (or nothing was loaded):
 * take the document and drop the fetched windows. `replace`: the caller
 * changed something itself (wall marks, a run started) - take the document,
 * keep the windows. `job`: only the skeleton run's progress moved - keep the
 * document and its windows, take the job. `same`: nothing to do.
 */
export function pollStep(previous: PollDocument | null, next: PollDocument, forced: boolean): PollStep {
  if (previous === null || overlayKey(previous) !== overlayKey(next)) return 'replace-and-clear'
  if (forced) return 'replace'
  return JSON.stringify(previous.skeleton_job) === JSON.stringify(next.skeleton_job) ? 'same' : 'job'
}

/** A failed load replaces the page only when there is nothing to keep showing. */
export function loadFailureView(hasDocument: boolean): 'page' | 'inline' {
  return hasDocument ? 'inline' : 'page'
}

export interface WindowFailure {
  failures: number
  retryAt: number
}

export const RETRY_FIRST_MS = 2000
export const RETRY_MAX_MS = 60000

/** How long to leave a window alone after its n-th failure in a row. */
export function retryDelayMs(failures: number): number {
  return Math.min(RETRY_MAX_MS, RETRY_FIRST_MS * 2 ** Math.max(0, failures - 1))
}

/** The record of one more failure, at `nowMs`. */
export function failedAgain(previous: WindowFailure | undefined, nowMs: number): WindowFailure {
  const failures = (previous?.failures ?? 0) + 1
  return { failures, retryAt: nowMs + retryDelayMs(failures) }
}

/** Whether a window may be asked for now: never failed, or its wait is over. */
export function mayFetch(failure: WindowFailure | undefined, nowMs: number): boolean {
  return failure === undefined || nowMs >= failure.retryAt
}

/** An answer belongs to the windows only if they were not cleared since it was asked for. */
export function isCurrent(askedInGeneration: number, generation: number): boolean {
  return askedInGeneration === generation
}
