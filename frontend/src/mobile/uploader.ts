import { PhoneApiError, phoneApi, withRetry } from './client'
import type { SubmissionView } from '../companion/types'

/**
 * Resumable, chunked upload of a submission's files.
 *
 * The server is the record of what has arrived: before sending anything,
 * the uploader asks which byte ranges of each file are still missing and
 * sends only those. That one rule covers every interruption the same way -
 * a dropped chunk, a phone that slept, a page the browser discarded and
 * the user reopened - and re-sending a chunk the server already has is a
 * harmless no-op on its side.
 */

export interface UploadJob {
  slot: string
  file: File
}

export interface UploadProgress {
  /** slot -> bytes the server holds. */
  sent: Record<string, number>
  /** Bytes that were already on the laptop before this run started. */
  alreadyThere: number
}

export interface UploadOptions {
  chunkBytes: number
  /** Pause between chunks, in ms. 0 in real use; the behaviour checks slow it down. */
  paceMs: number
  onProgress: (progress: UploadProgress) => void
  onWaiting: (waiting: boolean) => void
  isCancelled: () => boolean
}

export const DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024

export async function fetchSubmission(token: string, id: string): Promise<SubmissionView> {
  const all = await phoneApi.list(token)
  const found = all.find((s) => s.submission_id === id)
  if (!found) throw new PhoneApiError('The laptop no longer has this upload.', 404)
  return found
}

export async function uploadAll(
  token: string,
  submissionId: string,
  jobs: UploadJob[],
  options: UploadOptions,
): Promise<UploadProgress> {
  const status = await withRetry(
    () => fetchSubmission(token, submissionId),
    options.onWaiting,
    options.isCancelled,
  )
  const progress: UploadProgress = { sent: {}, alreadyThere: 0 }
  const plans = jobs.map((job) => {
    const known = status.files.find((f) => f.slot === job.slot)
    if (known && known.total_bytes !== job.file.size) {
      throw new PhoneApiError(
        `${job.file.name} isn't the file that was being sent - its size has changed. Pick the original, or start over.`,
        409,
      )
    }
    const missing: [number, number][] = known ? known.missing_ranges : [[0, job.file.size - 1]]
    const held = job.file.size - missing.reduce((sum, [a, b]) => sum + (b - a + 1), 0)
    progress.sent[job.slot] = held
    progress.alreadyThere += held
    return { job, missing }
  })
  options.onProgress({ ...progress, sent: { ...progress.sent } })

  for (const { job, missing } of plans) {
    for (const [first, last] of missing) {
      for (let start = first; start <= last; start += options.chunkBytes) {
        if (options.isCancelled()) throw new Error('cancelled')
        const end = Math.min(last, start + options.chunkBytes - 1)
        await withRetry(
          () => phoneApi.putChunk(token, submissionId, job.slot, job.file, start, end),
          options.onWaiting,
          options.isCancelled,
        )
        progress.sent[job.slot] += end - start + 1
        options.onProgress({ ...progress, sent: { ...progress.sent } })
        if (options.paceMs > 0) await new Promise((r) => window.setTimeout(r, options.paceMs))
      }
    }
  }
  return progress
}

/**
 * Asks the screen to stay on while uploading. Phones dim and lock in a
 * minute or two, and a locked phone suspends the page. Browsers only
 * offer this over HTTPS, so on the laptop's plain-HTTP address it is
 * usually unavailable and the page says to keep the screen on instead.
 */
export async function keepAwake(): Promise<() => void> {
  const wakeLock = (navigator as Navigator & {
    wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> }
  }).wakeLock
  if (!wakeLock || !window.isSecureContext) return () => {}
  try {
    const sentinel = await wakeLock.request('screen')
    return () => {
      sentinel.release().catch(() => {})
    }
  } catch {
    return () => {}
  }
}
