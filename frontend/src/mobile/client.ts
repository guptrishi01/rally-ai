import type { SlotView, StagedSubmission, SubmissionView } from '../companion/types'

/**
 * The phone's HTTP client: every call carries the device token, every
 * failure is sorted into one of two kinds, and that sorting is what the
 * retry logic below runs on.
 *
 * - PhoneApiError: the laptop answered and said no. Retrying the same
 *   request will get the same answer (except a 5xx, which is retried).
 * - NetworkError: the laptop did not answer - Wi-Fi dropped, the phone
 *   slept, the laptop is off. Always worth trying again, later.
 */

export class PhoneApiError extends Error {
  status: number
  /** The laptop's parsed JSON reply, or null when it sent none. */
  body: Record<string, unknown> | null

  constructor(message: string, status: number, body: Record<string, unknown> | null = null) {
    super(message)
    this.status = status
    this.body = body
  }
}

export class NetworkError extends Error {}

const DEFAULT_TIMEOUT_MS = 20_000
// A chunk over slow Wi-Fi takes a while; a stalled one must still give up
// eventually, or a phone that changed networks waits on a dead socket.
const CHUNK_TIMEOUT_MS = 120_000

async function call<T>(
  path: string,
  init: RequestInit & { token?: string | null; timeoutMs?: number } = {},
): Promise<T> {
  const { token, timeoutMs = DEFAULT_TIMEOUT_MS, headers, ...rest } = init
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)
  let response: Response
  try {
    response = await fetch(path, {
      ...rest,
      headers: {
        ...(headers as Record<string, string> | undefined),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      signal: controller.signal,
      cache: 'no-store',
    })
  } catch {
    throw new NetworkError("Can't reach the laptop.")
  } finally {
    window.clearTimeout(timer)
  }
  const contentType = response.headers.get('content-type') ?? ''
  let body: Record<string, unknown> | null = null
  if (contentType.includes('application/json')) {
    try {
      const parsed: unknown = await response.json()
      body = parsed !== null && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
    } catch {
      body = null
    }
  }
  if (!response.ok) {
    const message =
      typeof body?.error === 'string' ? body.error : `The laptop answered ${response.status}.`
    throw new PhoneApiError(message, response.status, body)
  }
  return body as T
}

function json(method: string, payload: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }
}

export const phoneApi = {
  /**
   * Redeems a pairing code. A phone pairing again passes the token it
   * already holds (as a Bearer header and a "replaces" field), so the
   * laptop revokes it and keeps one entry per phone. A laptop that does not
   * know about replacing simply ignores both.
   */
  pair: (code: string, deviceName: string, currentToken: string | null = null) =>
    call<{ token: string; device_name: string; paired_at: string }>('/api/pair', {
      ...json('POST', {
        code,
        device_name: deviceName,
        ...(currentToken ? { replaces: currentToken } : {}),
      }),
      token: currentToken,
    }),

  /** Best effort: revokes this token on the laptop when the server supports it. */
  unpair: (token: string) => call<unknown>('/api/pair', { method: 'DELETE', token }),

  list: (token: string) => call<SubmissionView[]>('/api/submissions', { token }),

  create: (token: string, idempotencyKey: string, metadata: Record<string, string | number>) =>
    call<SubmissionView>('/api/submissions', {
      ...json('POST', { idempotency_key: idempotencyKey, metadata }),
      token,
    }),

  /**
   * Sends `bytes` as bytes start..start+size-1 of a file of `total` bytes,
   * with their SHA-256 so the laptop can refuse them (422) if they arrive
   * damaged.
   *
   * The body is a Blob, not a typed array: Chromium spent ~400 ms of the
   * page's thread handing an 8 MB Uint8Array to fetch() against ~11 ms for
   * a Blob. The Blob is a whole request body (no streaming request bodies,
   * which iOS Safari lacks), and is reusable, so a retry sends it again.
   */
  putChunk: (
    token: string,
    id: string,
    slot: string,
    bytes: Blob,
    start: number,
    total: number,
    sha256: string,
  ) =>
    call<SlotView>(`/api/submissions/${id}/files/${encodeURIComponent(slot)}`, {
      method: 'PUT',
      token,
      timeoutMs: CHUNK_TIMEOUT_MS,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Range': `bytes ${start}-${start + bytes.size - 1}/${total}`,
        'X-Chunk-SHA256': sha256,
      },
      body: bytes,
    }),

  /** Declares a whole file's SHA-256; 200 = the laptop's copy matches, 422 = it does not. */
  declareSha256: (token: string, id: string, slot: string, sha256: string) =>
    call<SlotView>(`/api/submissions/${id}/files/${encodeURIComponent(slot)}/sha256`, {
      ...json('POST', { sha256 }),
      token,
      // The laptop hashes the whole stored file before answering.
      timeoutMs: 10 * 60_000,
    }),

  /** Drops one file on the laptop so it can be sent again from the start. */
  resetFile: (token: string, id: string, slot: string) =>
    call<unknown>(`/api/submissions/${id}/files/${encodeURIComponent(slot)}`, {
      method: 'DELETE',
      token,
    }),

  /**
   * Records the recording-consent tick on an upload already on the laptop
   * (one sent before the phone carried it); /complete refuses without it.
   */
  consent: (token: string, id: string) =>
    call<unknown>(`/api/submissions/${id}/consent`, {
      ...json('POST', { recording_consent: true }),
      token,
    }),

  complete: (token: string, id: string) =>
    call<StagedSubmission>(`/api/submissions/${id}/complete`, {
      method: 'POST',
      token,
      // Staging copies the video into place, re-reads the copy to check its
      // SHA-256, and parses the export - minutes for a 10 GB recording.
      timeoutMs: 60 * 60_000,
    }),

  discard: (token: string, id: string) =>
    call<unknown>(`/api/submissions/${id}`, { method: 'DELETE', token }),
}

/**
 * Whether a refusal from /complete means another staging of the same
 * submission is already running on the laptop (a phone that timed out and
 * retried, or "Stage now" pressed there). Every other 409 from /complete
 * means bytes are missing, unverified or refused for disk space, which
 * waiting does not fix; this one is fixed only by waiting. The laptop marks
 * it with `staging: "in_progress"`, which is read first; the words are
 * matched only for a laptop too old to send that field.
 */
export function isAlreadyStaging(error: unknown): boolean {
  if (!(error instanceof PhoneApiError) || error.status !== 409) return false
  if (error.body && 'staging' in error.body) return error.body.staging === 'in_progress'
  return /already being staged/i.test(error.message)
}

/**
 * Asks the laptop to stage a submission, waiting out a staging of it that is
 * already running there.
 *
 * While the laptop answers "already being staged", this asks again with
 * backoff (2s, 4s, 8s, 16s, then every 30s), for as long as it takes: staging
 * a long recording takes minutes. Asking /complete again - rather than only
 * reading the submission's state - is what makes the wait end correctly
 * whichever way the other staging ends: once it is staged, /complete answers
 * with the staged match and its flags; if it failed or stopped short (bytes
 * missing, a file that did not verify), /complete either stages it afresh or
 * gives the real reason, instead of the phone waiting on a state that will
 * never change. Network trouble on any one ask is retried by withRetry.
 *
 * Args:
 *   token: The device token.
 *   id: The submission to stage.
 *   onWaiting: Told when an ask is waiting on the network.
 *   isCancelled: Stops the wait; the last refusal is then rethrown.
 *   onStillStaging: Told each time the laptop says it is still staging.
 *   sleep: How to wait between asks (replaceable for tests).
 *
 * Returns:
 *   The staged submission as the laptop reports it. Its `flags` field may
 *   be absent, which the caller must read as "unknown", never as "none".
 *
 * Throws:
 *   PhoneApiError: Any refusal other than "already being staged", or that
 *     one when cancelled.
 *   NetworkError: Only when cancelled while the laptop was unreachable.
 */
export async function completeWhenFree(
  token: string,
  id: string,
  onWaiting: (waiting: boolean) => void,
  isCancelled: () => boolean = () => false,
  onStillStaging: () => void = () => {},
  sleep: (ms: number) => Promise<void> = sleepOrWake,
): Promise<StagedSubmission> {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await withRetry(() => phoneApi.complete(token, id), onWaiting, isCancelled)
    } catch (error) {
      if (!isAlreadyStaging(error) || isCancelled()) throw error
      onStillStaging()
      await sleep(Math.min(30_000, 2000 * 2 ** Math.min(attempt, 4)))
      if (isCancelled()) throw error
    }
  }
}

/**
 * How many points the laptop flagged for review, or null when its reply
 * did not say. A missing or malformed `flags` field is unknown - a retry
 * that lands on an already-staged submission gets the record without the
 * staging payload - and must never be shown as "nothing was flagged".
 */
export function flagCount(staged: { flags?: unknown }): number | null {
  return Array.isArray(staged.flags) ? staged.flags.length : null
}

/** Whether a failure is the kind that a later retry can fix. */
export function isRetryable(error: unknown): boolean {
  if (error instanceof NetworkError) return true
  return error instanceof PhoneApiError && error.status >= 500
}

/**
 * Waits `ms`, but wakes early when the phone comes back: the network
 * returns, or the page is shown again after the phone slept. Either is
 * the moment a stalled upload should try again, not 30 seconds later.
 */
export function sleepOrWake(ms: number): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      window.clearTimeout(timer)
      window.removeEventListener('online', done)
      document.removeEventListener('visibilitychange', onVisible)
      resolve()
    }
    const onVisible = () => {
      if (document.visibilityState === 'visible') done()
    }
    const timer = window.setTimeout(done, ms)
    window.addEventListener('online', done)
    document.addEventListener('visibilitychange', onVisible)
  })
}

/**
 * Runs a request until it succeeds or fails for a reason a retry can't fix.
 *
 * Backs off 1s, 2s, 4s... up to 30s between attempts, forever: a phone
 * left on the bench while the laptop reboots should simply carry on when
 * it can. The caller is told when it is waiting, so the page can say so.
 */
export async function withRetry<T>(
  run: () => Promise<T>,
  onWaiting: (waiting: boolean) => void,
  isCancelled: () => boolean = () => false,
): Promise<T> {
  let attempt = 0
  for (;;) {
    try {
      const result = await run()
      onWaiting(false)
      return result
    } catch (error) {
      if (!isRetryable(error) || isCancelled()) throw error
      onWaiting(true)
      attempt += 1
      await sleepOrWake(Math.min(30_000, 1000 * 2 ** Math.min(attempt - 1, 5)))
      if (isCancelled()) throw error
    }
  }
}
