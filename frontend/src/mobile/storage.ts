/**
 * What the phone remembers between visits, in localStorage.
 *
 * Two things, both small: the device token (so pairing is once), and the
 * upload in progress (so a page the phone threw away while asleep can pick
 * up where it stopped). The files themselves can't be stored - a browser
 * hands a page a file only for as long as the page lives - so a resumed
 * upload asks for them again and checks they are the same by name and size.
 *
 * Every access is wrapped: private browsing and blocked storage throw, and
 * the page must still work for the visit, just without remembering.
 */

const KEY = 'rally-ai.phone.v1'

export interface PendingFile {
  slot: string
  name: string
  size: number
}

export interface PendingUpload {
  idempotencyKey: string
  submissionId: string | null
  metadata: Record<string, string | number>
  files: PendingFile[]
  startedAt: string
}

export interface StagedResult {
  opponent: string
  date: string
  jsonFilename: string
  flags: number
  notes: string[]
  resumedBytes: number
}

export interface Stored {
  token: string | null
  deviceName: string | null
  pending: PendingUpload | null
  lastResult: StagedResult | null
  /** The form as last typed, so details entered at the court survive a reload. */
  draft: Record<string, string> | null
}

const EMPTY: Stored = {
  token: null,
  deviceName: null,
  pending: null,
  lastResult: null,
  draft: null,
}

export function load(): Stored {
  try {
    const raw = window.localStorage.getItem(KEY)
    if (!raw) return { ...EMPTY }
    const parsed = JSON.parse(raw)
    return { ...EMPTY, ...(parsed && typeof parsed === 'object' ? parsed : {}) }
  } catch {
    return { ...EMPTY }
  }
}

export function save(patch: Partial<Stored>): Stored {
  const next = { ...load(), ...patch }
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next))
  } catch {
    // Not remembered; this visit still works.
  }
  return next
}
