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

/**
 * Where the whole-file SHA-256 of one upload slot has got to: the
 * hasher's saved state after `offset` bytes, or the finished digest. Saved
 * after every chunk, so a page the phone discarded carries on hashing from
 * there instead of re-reading 10 GB from the start.
 */
export interface HashProgress {
  name: string
  size: number
  offset: number
  state?: string
  sha256?: string
}

export interface VerifiedFile {
  name: string
  sha256: string
  bytes: number
}

export interface StagedResult {
  opponent: string
  date: string
  jsonFilename: string
  /**
   * Points flagged for review, or null when the laptop's reply did not say
   * (never 0 then: 0 would read as "nothing flagged"). Pages before this
   * one stored NaN, which JSON also saved as null.
   */
  flags: number | null
  /**
   * Open "Games & sets" discrepancies (games or sets that do not add up to
   * the score) - finalize waits on these as well as on flagged points. Null
   * or absent when the laptop's reply did not say (a retry that found the
   * match already staged, or a result saved by an older page): the line is
   * then left out, never shown as 0.
   */
  gamesRemaining?: number | null
  notes: string[]
  resumedBytes: number
  /** Each file as the laptop verified it (absent on results saved by older pages). */
  verified?: VerifiedFile[]
  /** Sent with no export: the laptop tracks the video, after Start is pressed there. */
  tracking?: boolean
  /** A wall-practice session (kind "practice"): never a match. */
  practice?: boolean
}

export interface Stored {
  token: string | null
  /**
   * The token the laptop unpaired this phone from, kept only until the phone
   * pairs again: sent then as `replaces`, it lets the laptop hand this phone
   * back its own uploads (an upload interrupted by the unpairing carries
   * on). Cleared on pairing, and never kept when the person unpairs here.
   */
  previousToken: string | null
  deviceName: string | null
  pending: PendingUpload | null
  lastResult: StagedResult | null
  /** The form as last typed, so details entered at the court survive a reload. */
  draft: Record<string, string> | null
  /** "<submission id>/<slot>" -> whole-file hash progress. */
  hashes: Record<string, HashProgress>
  /** The form's Match | Practice slider, as last set. */
  mode?: 'match' | 'practice'
  /** The practice form as last typed. */
  practiceDraft: Record<string, string> | null
}

const EMPTY: Stored = {
  token: null,
  previousToken: null,
  deviceName: null,
  pending: null,
  lastResult: null,
  draft: null,
  hashes: {},
  practiceDraft: null,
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

function hashKey(submissionId: string, slot: string): string {
  return `${submissionId}/${slot}`
}

/** The saved hash progress for a slot, if it is for this same file (name and size). */
export function loadHash(
  submissionId: string,
  slot: string,
  file: { name: string; size: number },
): HashProgress | null {
  const found = (load().hashes ?? {})[hashKey(submissionId, slot)]
  if (!found || found.name !== file.name || found.size !== file.size) return null
  return found
}

export function saveHash(submissionId: string, slot: string, progress: HashProgress | null): void {
  const hashes = { ...(load().hashes ?? {}) }
  if (progress) hashes[hashKey(submissionId, slot)] = progress
  else delete hashes[hashKey(submissionId, slot)]
  save({ hashes })
}

/** Forgets every slot's hash progress for one submission (finished or discarded). */
export function clearHashes(submissionId: string): void {
  const hashes = { ...(load().hashes ?? {}) }
  for (const key of Object.keys(hashes)) {
    if (key.startsWith(`${submissionId}/`)) delete hashes[key]
  }
  save({ hashes })
}
