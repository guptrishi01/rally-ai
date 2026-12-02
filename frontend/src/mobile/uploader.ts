import { PhoneApiError, phoneApi, withRetry } from './client'
import type { SubmissionView } from '../companion/types'
import { chunkSha256, decodeState, encodeState, newSha256 } from './hashing'
import * as storage from './storage'

/**
 * Resumable, chunked, verified upload of a submission's files.
 *
 * The server is the record of what has arrived: before sending anything,
 * the uploader asks which byte ranges of each file are still missing and
 * sends only those. That one rule covers every interruption the same way -
 * a dropped chunk, a phone that slept, a page the browser discarded and
 * the user reopened - and re-sending a chunk the server already has is a
 * harmless no-op on its side.
 *
 * On top of that, nothing is trusted to have arrived intact until it is
 * checked (webapp/integrity.py on the laptop):
 *
 * - every chunk carries its SHA-256; the laptop refuses a damaged one
 *   (422) and it is sent again;
 * - each file is read once, front to back, and that same read feeds a
 *   running whole-file SHA-256 - the file is never read twice in the
 *   normal case. The hasher's state is saved after every chunk, so a page
 *   the phone discarded resumes hashing where it stopped. If it cannot
 *   (state lost, or the laptop is missing bytes before that point), the
 *   file is re-read from the start: bytes the laptop already holds are
 *   only hashed, not sent again. Correctness over speed.
 * - the finished digest is declared to the laptop, which hashes its own
 *   assembled copy and answers verified or not. A mismatch is re-checked
 *   once from a fresh read of the file; if it still differs, the upload
 *   stops with an IntegrityFailure naming the file.
 *
 * Why hash while uploading rather than in a pass before: a pass first
 * reads 10 GB with nothing being sent, and iOS suspends a backgrounded or
 * locked page - so the pass itself would need resuming. Folding the hash
 * into the upload's own read means one read, one thing to resume.
 */

export interface UploadJob {
  slot: string
  file: File
}

export interface UploadProgress {
  /** slot -> bytes the server holds. */
  sent: Record<string, number>
  /** slot -> bytes read into the whole-file hash so far. */
  hashed: Record<string, number>
  /** slot -> the verified file, once the laptop's copy matched. */
  verified: Record<string, storage.VerifiedFile>
  /** The slot being read only to finish its hash (nothing to send), if any. */
  checking: string | null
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

/** A file whose bytes on the laptop do not match the phone's, after every retry. */
export class IntegrityFailure extends Error {
  slot: string
  fileName: string

  constructor(slot: string, fileName: string, message: string) {
    super(message)
    this.slot = slot
    this.fileName = fileName
  }
}

export const DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
/** How many times one damaged chunk is resent before giving up on the file. */
const CHUNK_RESENDS = 5

export async function fetchSubmission(token: string, id: string): Promise<SubmissionView> {
  const all = await phoneApi.list(token)
  const found = all.find((s) => s.submission_id === id)
  if (!found) throw new PhoneApiError('The laptop no longer has this upload.', 404)
  return found
}

function snapshot(progress: UploadProgress): UploadProgress {
  return {
    ...progress,
    sent: { ...progress.sent },
    hashed: { ...progress.hashed },
    verified: { ...progress.verified },
  }
}

/** The parts of [first, last] that fall inside the missing ranges. */
function missingWithin(
  missing: [number, number][],
  first: number,
  last: number,
): [number, number][] {
  const parts: [number, number][] = []
  for (const [a, b] of missing) {
    const start = Math.max(a, first)
    const end = Math.min(b, last)
    if (start <= end) parts.push([start, end])
  }
  return parts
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
  const progress: UploadProgress = {
    sent: {},
    hashed: {},
    verified: {},
    checking: null,
    alreadyThere: 0,
  }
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
    progress.hashed[job.slot] = 0
    progress.alreadyThere += held
    if (known?.verified && known.server_sha256) {
      progress.verified[job.slot] = {
        name: job.file.name,
        sha256: known.server_sha256,
        bytes: known.total_bytes,
      }
      progress.hashed[job.slot] = job.file.size
    }
    return { job, missing }
  })
  options.onProgress(snapshot(progress))

  const chunkHasher = await newSha256()
  for (const { job, missing } of plans) {
    if (progress.verified[job.slot]) continue
    let digest = await sendAndHash(token, submissionId, job, missing, chunkHasher, progress, options)
    let answer = await declare(token, submissionId, job, digest, options)
    if (answer === 'mismatch') {
      // Rule out the phone's side first: a stale saved hash state, or a
      // file that read differently last time. Re-read it from the start
      // (nothing is re-sent: the laptop holds every byte) and ask again.
      storage.saveHash(submissionId, job.slot, null)
      digest = await sendAndHash(token, submissionId, job, [], chunkHasher, progress, options)
      answer = await declare(token, submissionId, job, digest, options)
    }
    if (answer === 'mismatch') {
      storage.saveHash(submissionId, job.slot, null)
      throw new IntegrityFailure(
        job.slot,
        job.file.name,
        `${job.file.name} did not verify: the laptop's copy is not byte-for-byte the file on this phone. ` +
          'Send it again from the start.',
      )
    }
    if (answer === 'incomplete') {
      // The laptop lost bytes since it listed them (a reset elsewhere). Go round again.
      throw new PhoneApiError(`Still waiting on bytes for: ${job.slot}`, 409)
    }
    progress.verified[job.slot] = { name: job.file.name, sha256: digest, bytes: job.file.size }
    options.onProgress(snapshot(progress))
  }
  return progress
}

/**
 * Reads one file front to back, sending whatever the laptop is missing and
 * feeding every byte into the whole-file hash.
 *
 * @returns The file's SHA-256 (hex).
 */
async function sendAndHash(
  token: string,
  submissionId: string,
  job: UploadJob,
  missing: [number, number][],
  chunkHasher: Awaited<ReturnType<typeof newSha256>>,
  progress: UploadProgress,
  options: UploadOptions,
): Promise<string> {
  const { file, slot } = job
  const size = file.size
  const fileHasher = await newSha256()
  let offset = 0

  const saved = storage.loadHash(submissionId, slot, file)
  const firstMissing = missing.length > 0 ? missing[0][0] : size
  if (saved?.sha256 && missing.length === 0) {
    return saved.sha256
  }
  if (saved?.state && saved.offset > 0 && saved.offset <= firstMissing) {
    // Carry on hashing from where the last page stopped. Only safe when
    // nothing before that point still has to be sent - otherwise those
    // bytes must be read again anyway, so start over.
    try {
      fileHasher.load(decodeState(saved.state))
      offset = saved.offset
    } catch {
      fileHasher.init()
      offset = 0
    }
  }
  progress.hashed[slot] = offset

  while (offset < size) {
    if (options.isCancelled()) throw new Error('cancelled')
    const last = Math.min(size - 1, offset + options.chunkBytes - 1)
    const toSend = missingWithin(missing, offset, last)
    progress.checking = toSend.length === 0 ? slot : null
    const bytes = new Uint8Array(await file.slice(offset, last + 1).arrayBuffer())
    if (bytes.length !== last - offset + 1) {
      throw new IntegrityFailure(
        slot,
        file.name,
        `${file.name} could not be read in full on this phone (got ${bytes.length} of ${last - offset + 1} bytes at ${offset}).`,
      )
    }

    for (const [start, end] of toSend) {
      const piece = bytes.slice(start - offset, end - offset + 1)
      const sha = await chunkSha256(chunkHasher, piece)
      await sendChunk(token, submissionId, job, piece, start, sha, options)
      progress.sent[slot] += piece.length
    }

    fileHasher.update(bytes)
    offset = last + 1
    progress.hashed[slot] = offset
    storage.saveHash(submissionId, slot, {
      name: file.name,
      size,
      offset,
      state: encodeState(fileHasher.save()),
    })
    options.onProgress(snapshot(progress))
    if (toSend.length > 0 && options.paceMs > 0) {
      await new Promise((r) => window.setTimeout(r, options.paceMs))
    }
  }

  progress.checking = null
  const digest = fileHasher.digest('hex')
  storage.saveHash(submissionId, slot, { name: file.name, size, offset: size, sha256: digest })
  return digest
}

async function sendChunk(
  token: string,
  submissionId: string,
  job: UploadJob,
  piece: Uint8Array<ArrayBuffer>,
  start: number,
  sha: string,
  options: UploadOptions,
): Promise<void> {
  for (let attempt = 1; ; attempt += 1) {
    try {
      await withRetry(
        () => phoneApi.putChunk(token, submissionId, job.slot, piece, start, job.file.size, sha),
        options.onWaiting,
        options.isCancelled,
      )
      return
    } catch (error) {
      // 422: the laptop received these bytes damaged and recorded nothing. Send them again.
      if (error instanceof PhoneApiError && error.status === 422 && attempt < CHUNK_RESENDS) {
        continue
      }
      if (error instanceof PhoneApiError && error.status === 422) {
        throw new IntegrityFailure(
          job.slot,
          job.file.name,
          `${job.file.name}: bytes from ${start} kept arriving damaged (${CHUNK_RESENDS} tries). ` +
            'Check the Wi-Fi and try again.',
        )
      }
      throw error
    }
  }
}

async function declare(
  token: string,
  submissionId: string,
  job: UploadJob,
  digest: string,
  options: UploadOptions,
): Promise<'verified' | 'mismatch' | 'incomplete'> {
  try {
    const slot = await withRetry(
      () => phoneApi.declareSha256(token, submissionId, job.slot, digest),
      options.onWaiting,
      options.isCancelled,
    )
    return slot.verified ? 'verified' : 'incomplete'
  } catch (error) {
    if (error instanceof PhoneApiError && error.status === 422) return 'mismatch'
    throw error
  }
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
