/**
 * Shapes shared by the phone companion's two pages: the laptop's Overview
 * panel and the phone page at /mobile. They mirror webapp/submissions.py's
 * Submission.to_dict / SlotState.to_dict and webapp/companion.py's routes.
 */

export type SubmissionState = 'awaiting_files' | 'uploading' | 'staged' | 'failed'

export interface SlotView {
  slot: string
  total_bytes: number
  received_bytes: number
  complete: boolean
  next_offset: number
  missing_ranges: [number, number][]
  /** The whole file's SHA-256 as the phone declared it (webapp/integrity.py). */
  client_sha256: string | null
  /** The SHA-256 the laptop computed from the bytes it stored. */
  server_sha256: string | null
  /** Every byte arrived and the two SHA-256s are equal. */
  verified: boolean
  verified_at: string | null
  verify_error: string | null
  chunks_hashed: number
  chunks_rejected: number
}

/** One file of the upload manifest written when a submission is staged. */
export interface ManifestFile {
  slot: string
  kind: 'export' | 'video'
  bytes: number
  phone_sha256: string
  server_sha256: string
  staged_sha256: string
  staged_as: string
  chunks_hashed: number
  chunks_rejected: number
}

export interface UploadManifest {
  all_verified: boolean
  files: ManifestFile[]
  path?: string
}

export interface SubmissionView {
  submission_id: string
  idempotency_key: string
  metadata: Record<string, string | number>
  state: SubmissionState
  created_at: string
  updated_at: string
  files: SlotView[]
  json_filename: string | null
  error: string | null
  manifest?: UploadManifest | null
}

/** What the laptop inbox adds on top (webapp/companion.py submission_view). */
export interface InboxSubmission extends SubmissionView {
  bytes_total: number
  bytes_received: number
  files_verified: number
  ready: boolean
  /** No export: a single video, which staging registers for tracking on the laptop. */
  track_video?: boolean
  /** Notes staging wrote about the upload (e.g. the same export, byte for byte, as another). */
  upload_notes: string[]
}

export interface PairedDevice {
  id: string
  name: string
  paired_at: string
}

export interface CompanionInbox {
  lan_enabled: boolean
  devices: PairedDevice[]
  submissions: InboxSubmission[]
}

export interface PairingLink {
  address: string
  url: string
  qr: { size: number; path: string }
}

export interface PairingCode {
  code: string
  expires_at: string
  ttl_seconds: number
  lan_enabled: boolean
  links: PairingLink[]
}

/** POST /api/submissions/<id>/complete once staged: the record plus _stage_match's payload. */
export interface StagedSubmission extends SubmissionView {
  flags?: unknown[]
  import_notes?: string[]
  upload_notes?: string[]
  /** Open items of the laptop's "Games & sets" review step; absent or null when not reported. */
  games_remaining?: number | null
  /**
   * Present when the match was sent with a video and no export: it is
   * registered for tracking and waits for Start on the laptop ("ready"),
   * then "running", "staged" once tracked.
   */
  tracking?: { json_filename: string; state: string; video: string | null } | null
}

/** The first 12 hex characters of a SHA-256 - what both pages show for a checked file. */
export function shortSha(sha256: string | null | undefined): string {
  return (sha256 ?? '').slice(0, 12)
}

/** "4821 0937" - an 8-digit code is easier to read off a screen in two halves. */
export function spacedCode(code: string): string {
  return code.length === 8 ? `${code.slice(0, 4)} ${code.slice(4)}` : code
}

/**
 * 1.2 GB / 340 KB - for file sizes and progress, never for figures that are counted.
 *
 * Decimal units (1 KB = 1000 bytes), as iOS Files and Android show sizes, so a
 * 400,000-byte file reads "400 KB" here and "400,000 bytes" on the done screen.
 */
export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`
  const units = ['KB', 'MB', 'GB']
  let value = bytes / 1000
  let unit = 0
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000
    unit += 1
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`
}
