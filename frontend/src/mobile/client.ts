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

  constructor(message: string, status: number) {
    super(message)
    this.status = status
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
  let body: { error?: string } | null = null
  if (contentType.includes('application/json')) {
    try {
      body = await response.json()
    } catch {
      body = null
    }
  }
  if (!response.ok) {
    throw new PhoneApiError(body?.error ?? `The laptop answered ${response.status}.`, response.status)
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
  pair: (code: string, deviceName: string) =>
    call<{ token: string; device_name: string; paired_at: string }>(
      '/api/pair',
      json('POST', { code, device_name: deviceName }),
    ),

  /** Best effort: revokes this token on the laptop when the server supports it. */
  unpair: (token: string) => call<unknown>('/api/pair', { method: 'DELETE', token }),

  list: (token: string) => call<SubmissionView[]>('/api/submissions', { token }),

  create: (token: string, idempotencyKey: string, metadata: Record<string, string | number>) =>
    call<SubmissionView>('/api/submissions', {
      ...json('POST', { idempotency_key: idempotencyKey, metadata }),
      token,
    }),

  /**
   * Sends bytes start..end (inclusive) of a file of `total` bytes, with
   * their SHA-256 so the laptop can refuse them (422) if they arrive damaged.
   */
  putChunk: (
    token: string,
    id: string,
    slot: string,
    bytes: Uint8Array<ArrayBuffer>,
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
        'Content-Range': `bytes ${start}-${start + bytes.length - 1}/${total}`,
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
