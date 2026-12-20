import { PhoneApiError, phoneApi, sleepOrWake, withRetry } from './client'
import type { SubmissionView } from '../companion/types'
import { decodeState, encodeState, type FileHashing, openHashing } from './hashing'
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
 *
 * The reading and hashing run in a Web Worker (see hashing.ts), so the
 * page stays responsive while a chunk is hashed; where no worker can be
 * started they run on the page in small slices instead.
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
  /** True while waiting for the network; 'reading' while a file read is retried. */
  onWaiting: (waiting: boolean | 'reading') => void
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
/** How many times a picked file that could not be read is tried again before giving up. */
const READ_RETRIES = 4

/**
 * Whether a failure is the phone being unable to read the picked file.
 *
 * Browsers say NotReadableError. It can pass: iOS may hold a picked video
 * back while Safari is in the background (and Playwright's WebKit fails
 * every file read while its network is switched off - measured
 * 2026-12-09). It can also last: iOS may have let go of its copy of the
 * file. A failed read changes nothing in the hash state (the bytes are
 * read before any are hashed), so reading again is safe.
 */
function isUnreadable(error: unknown): boolean {
  if (typeof DOMException !== 'undefined' && error instanceof DOMException) {
    return error.name === 'NotReadableError'
  }
  // From the hashing worker the error arrives as its text.
  return error instanceof Error && /NotReadableError/.test(error.message)
}

/** Starts hashing.ts as a worker. The literal `new URL(...)` is what Vite bundles. */
function startHashWorker(): Worker {
  return new Worker(new URL('./hashing.ts', import.meta.url), { type: 'module' })
}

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

  const hashing = await openHashing(startHashWorker)
  try {
    await uploadEach(token, submissionId, plans, hashing, progress, options)
  } finally {
    hashing.close()
  }
  return progress
}

async function uploadEach(
  token: string,
  submissionId: string,
  plans: { job: UploadJob; missing: [number, number][] }[],
  hashing: FileHashing,
  progress: UploadProgress,
  options: UploadOptions,
): Promise<void> {
  for (const { job, missing } of plans) {
    if (progress.verified[job.slot]) continue
    let digest = await sendAndHash(token, submissionId, job, missing, hashing, progress, options)
    let answer = await declare(token, submissionId, job, digest, options)
    if (answer === 'mismatch') {
      // Rule out the phone's side first: a stale saved hash state, or a
      // file that read differently last time. Re-read it from the start
      // (nothing is re-sent: the laptop holds every byte) and ask again.
      storage.saveHash(submissionId, job.slot, null)
      digest = await sendAndHash(token, submissionId, job, [], hashing, progress, options)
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
      throw new PhoneApiError(
        `The laptop is still missing part of ${job.file.name}. Press Try again: only the missing part is sent.`,
        409,
      )
    }
    progress.verified[job.slot] = { name: job.file.name, sha256: digest, bytes: job.file.size }
    options.onProgress(snapshot(progress))
  }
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
  hashing: FileHashing,
  progress: UploadProgress,
  options: UploadOptions,
): Promise<string> {
  const { file, slot } = job
  const size = file.size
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
      await hashing.start(decodeState(saved.state))
      offset = saved.offset
    } catch {
      offset = 0
    }
  }
  if (offset === 0) await hashing.start(null)
  progress.hashed[slot] = offset

  while (offset < size) {
    if (options.isCancelled()) throw new Error('cancelled')
    const last = Math.min(size - 1, offset + options.chunkBytes - 1)
    const toSend = missingWithin(missing, offset, last)
    progress.checking = toSend.length === 0 ? slot : null
    // Read, checksum each piece to send and feed the whole-file hash, off the page's thread.
    // Each piece comes back as a Blob built from the bytes its SHA-256 was
    // computed over (see hashing.ts): a Blob body costs fetch() far less of
    // the page's time than a typed-array body, and the hash still covers
    // exactly what is sent.
    const { length, pieces, pieceSha256, state } = await readWithRetry(
      hashing,
      file,
      offset,
      last,
      toSend,
      options,
    )
    if (length !== last - offset + 1) {
      throw new IntegrityFailure(
        slot,
        file.name,
        `${file.name} could not be read in full on this phone (got ${length} of ${last - offset + 1} bytes at ${offset}).`,
      )
    }
    if (pieces.length !== toSend.length || pieceSha256.length !== toSend.length) {
      throw new Error(`${file.name}: the read at ${offset} did not return every piece to send.`)
    }

    for (const [index, [start, end]] of toSend.entries()) {
      const piece = pieces[index]
      if (piece.size !== end - start + 1) {
        throw new Error(`${file.name}: the piece at ${start} is ${piece.size} bytes, not ${end - start + 1}.`)
      }
      await sendChunk(token, submissionId, job, piece, start, pieceSha256[index], options)
      progress.sent[slot] += piece.size
    }

    offset = last + 1
    progress.hashed[slot] = offset
    storage.saveHash(submissionId, slot, {
      name: file.name,
      size,
      offset,
      state: encodeState(state),
    })
    options.onProgress(snapshot(progress))
    if (toSend.length > 0 && options.paceMs > 0) {
      await new Promise((r) => window.setTimeout(r, options.paceMs))
    }
  }

  progress.checking = null
  const digest = await hashing.digest()
  storage.saveHash(submissionId, slot, { name: file.name, size, offset: size, sha256: digest })
  return digest
}

/**
 * One read of the file, tried again while the phone cannot read it.
 *
 * Waits 2s, 4s, 6s... (waking early when the page is shown again or the
 * network comes back), showing the same "waiting" note as a network wait.
 *
 * Throws:
 *   Error: In plain words, naming the file, when it still cannot be read.
 */
async function readWithRetry(
  hashing: FileHashing,
  file: File,
  first: number,
  last: number,
  pieces: [number, number][],
  options: UploadOptions,
) {
  for (let attempt = 1; ; attempt += 1) {
    try {
      const result = await hashing.read(file, first, last, pieces)
      if (attempt > 1) options.onWaiting(false)
      return result
    } catch (error) {
      if (!isUnreadable(error) || options.isCancelled()) throw error
      if (attempt >= READ_RETRIES) {
        throw new Error(
          `This phone can't read ${file.name} any more - the phone may have let go of it while ` +
            'Safari was in the background. Reload this page and pick the same files again: it ' +
            'carries on from where it stopped.',
        )
      }
      options.onWaiting('reading')
      await sleepOrWake(2000 * attempt)
    }
  }
}

async function sendChunk(
  token: string,
  submissionId: string,
  job: UploadJob,
  piece: Blob,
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
 *
 * @returns How to let the screen go again, and whether it is held at all
 *   (false: the page must ask the person to turn Auto-Lock off).
 */
export async function keepAwake(): Promise<{ release: () => void; held: boolean }> {
  const none = { release: () => {}, held: false }
  const wakeLock = (navigator as Navigator & {
    wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> }
  }).wakeLock
  if (!wakeLock || !window.isSecureContext) return none
  try {
    const sentinel = await wakeLock.request('screen')
    return {
      release: () => {
        sentinel.release().catch(() => {})
      },
      held: true,
    }
  } catch {
    return none
  }
}
