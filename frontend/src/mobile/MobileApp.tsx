import { useEffect, useRef, useState } from 'react'
import { formatBytes, shortSha, spacedCode, type SubmissionView } from '../companion/types'
import type { StagedSubmission } from '../companion/types'
import {
  NetworkError,
  PhoneApiError,
  completeWhenFree,
  flagCount,
  isAlreadyStaging,
  phoneApi,
  withRetry,
} from './client'
import { randomKey, slotNames } from './files'
import MatchForm, { type Metadata } from './MatchForm'
import ModeToggle from './ModeToggle'
import type { SendMode } from './sendMode'
import PracticeForm from './PracticeForm'
import * as storage from './storage'
import {
  DEFAULT_CHUNK_BYTES,
  IntegrityFailure,
  fetchSubmission,
  keepAwake,
  uploadAll,
  type UploadJob,
  type UploadProgress,
} from './uploader'

type Screen = 'pair' | 'form' | 'sending' | 'resume' | 'done'

/** ?chunk= and ?pace= tune the upload; only the behaviour checks use them. */
function tuning(): { chunkBytes: number; paceMs: number } {
  const params = new URLSearchParams(window.location.search)
  const chunk = Number(params.get('chunk'))
  const pace = Number(params.get('pace'))
  return {
    chunkBytes:
      Number.isFinite(chunk) && chunk > 0
        ? Math.min(32 * 1024 * 1024, Math.max(16 * 1024, Math.floor(chunk)))
        : DEFAULT_CHUNK_BYTES,
    paceMs: Number.isFinite(pace) && pace > 0 ? Math.min(2000, Math.floor(pace)) : 0,
  }
}

function guessDeviceName(): string {
  const agent = navigator.userAgent
  if (/iPhone/.test(agent)) return 'iPhone'
  if (/iPad/.test(agent)) return 'iPad'
  if (/Android/.test(agent)) return 'Android phone'
  return 'Phone'
}

/** Reads (and removes) the pairing code a scanned QR code put in the URL fragment. */
function takeScannedCode(): string | null {
  const match = window.location.hash.match(/code=(\d{4,12})/)
  if (!match) return null
  window.history.replaceState(null, '', window.location.pathname + window.location.search)
  return match[1]
}

/** A duration as the pairing messages say it: "45 seconds", "1 minute", "5 minutes". */
function spokenDuration(seconds: number): string {
  const whole = Math.max(1, Math.round(seconds))
  if (whole < 60) return `${whole} second${whole === 1 ? '' : 's'}`
  const minutes = Math.ceil(whole / 60)
  return `${minutes} minute${minutes === 1 ? '' : 's'}`
}

/**
 * The words for a code the laptop would not redeem (401). The laptop's own
 * message comes first - it names its configured code lifetime; failing
 * that, the sentence is built from its `code_ttl_seconds`, and failing
 * both it names no lifetime rather than guess one.
 */
function refusedCodeMessage(error: PhoneApiError): string {
  if (typeof error.body?.error === 'string' && error.body.error.trim()) return error.body.error
  const ttl = error.body?.code_ttl_seconds
  const lifetime =
    typeof ttl === 'number' && Number.isFinite(ttl) && ttl > 0
      ? ` (a code works once, for ${spokenDuration(ttl)})`
      : ' (a code works once, and only for a few minutes)'
  return `That code didn't work - check the 8 digits, or make a new one on the laptop${lifetime}.`
}

/** Seconds the laptop asked a locked-out phone to wait (429), or 60 if it did not say. */
function lockedSeconds(error: PhoneApiError): number {
  const wait = error.body?.retry_after_seconds
  return typeof wait === 'number' && Number.isFinite(wait) && wait > 0 ? Math.ceil(wait) : 60
}

/** A countdown as "4 min 47 s" (or "47 s" under a minute). */
function minutesAndSeconds(total: number): string {
  const whole = Math.max(0, Math.ceil(total))
  const minutes = Math.floor(whole / 60)
  const seconds = whole % 60
  return minutes > 0 ? `${minutes} min ${seconds} s` : `${seconds} s`
}

/** Whether an upload is a wall-practice session (sent with kind "practice"). */
function isPractice(upload: { metadata: Record<string, string | number> }): boolean {
  return upload.metadata.kind === 'practice'
}

/** How a submission is named in the phone's lists: the opponent, or "Wall practice". */
function uploadTitle(metadata: Record<string, string | number>): string {
  return metadata.kind === 'practice' ? 'Wall practice' : String(metadata.opponent ?? '')
}

/** A message that already names what to do next (so no extra line is added). */
const SAYS_WHAT_TO_DO = /\b(press|send|sending|try|free|reload|pick|tick|check|start|pair|open)\b/i

function describe(error: unknown): string {
  if (error instanceof PhoneApiError || error instanceof NetworkError) return error.message
  return error instanceof Error ? error.message : 'Something went wrong.'
}

/**
 * A count from a staged result (flagged points, or open games and sets), or
 * null when it is unknown. A count the laptop did not report is stored as
 * null (an older page stored NaN, which JSON also turns into null), and a
 * result saved by an older page may hold anything - so only a finite,
 * non-negative number counts as known.
 */
function knownCount(count: unknown): number | null {
  return typeof count === 'number' && Number.isFinite(count) && count >= 0 ? count : null
}

/**
 * The done screen's line about the "Games & sets" review step, or null when
 * the laptop did not say how many are open (left out rather than shown as 0).
 */
function gamesLine(gamesRemaining: unknown): string | null {
  const games = knownCount(gamesRemaining)
  if (games === null) return null
  if (games === 0) return 'Games and sets: nothing to check.'
  // The count is every open item of the Games & sets step - unfinished games
  // as well as sets that do not match the score, and it is shown even when no
  // score was entered - so the line names the step, not one cause.
  return `Games and sets: ${games} to check in the Games & sets step on the laptop (unfinished games, or sets that don't match the score).`
}

const STATE_TEXT: Record<string, string> = {
  awaiting_files: 'Waiting for files',
  uploading: 'Upload incomplete',
  staged: 'On the laptop',
  failed: 'Could not stage',
}

function Header({ deviceName, onUnpair }: { deviceName: string | null; onUnpair?: () => void }) {
  return (
    <header className="flex items-baseline justify-between gap-4 border-b border-[var(--color-line)] pb-4">
      <p className="m-brand">Rally AI</p>
      {onUnpair ? (
        <button type="button" className="eyebrow" onClick={onUnpair}>
          {deviceName ? `${deviceName} · paired` : 'Paired'} &middot; unpair
        </button>
      ) : (
        <span className="eyebrow">Phone companion</span>
      )}
    </header>
  )
}

function ProgressBar({ value, total, label }: { value: number; total: number; label: string }) {
  const pct = total > 0 ? Math.min(100, Math.round((value / total) * 100)) : 0
  return (
    <div
      className="h-[8px] w-full overflow-hidden rounded-full bg-[var(--color-paper-sink)]"
      role="progressbar"
      aria-label={label}
      aria-valuenow={pct}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <div
        className="h-full rounded-full bg-[var(--color-accent)] transition-[width] duration-300"
        style={{ width: `${pct}%` }}
      />
    </div>
  )
}

/**
 * One file's integrity line: how far its SHA-256 has got, then the
 * laptop's verdict - "verified: <first 12 hex>, N bytes" once the laptop's
 * copy matched what this phone read.
 */
function FileCheck({
  job,
  progress,
  failed,
}: {
  job: UploadJob
  progress: UploadProgress | null
  failed: boolean
}) {
  const verified = progress?.verified[job.slot]
  const hashed = progress?.hashed[job.slot] ?? 0
  let text: string
  let color = 'var(--color-dim)'
  if (failed) {
    text = 'did not verify'
    color = 'var(--color-loss)'
  } else if (verified) {
    text = `verified: ${shortSha(verified.sha256)}, ${verified.bytes.toLocaleString()} bytes`
    color = 'var(--color-win)'
  } else if (progress?.checking === job.slot) {
    text = `checking (already on the laptop) ${formatBytes(hashed)} / ${formatBytes(job.file.size)}`
  } else if (hashed >= job.file.size && job.file.size > 0) {
    text = 'checking with the laptop…'
  } else {
    text = `checksum ${formatBytes(hashed)} / ${formatBytes(job.file.size)}`
  }
  return (
    <p
      className="num mt-1 break-all text-[12px]"
      style={{ color }}
      data-testid={`file-check-${job.slot}`}
    >
      {text}
    </p>
  )
}

export default function MobileApp() {
  const initial = useRef(storage.load()).current
  const [token, setToken] = useState<string | null>(initial.token)
  // The token the laptop revoked, if it did: sent as `replaces` when pairing
  // again so the laptop gives this phone its own uploads back. A ref: read
  // only when pairing, never rendered.
  const previousToken = useRef<string | null>(initial.previousToken)
  const [deviceName, setDeviceName] = useState<string>(initial.deviceName ?? guessDeviceName())
  // The code a scanned QR put in the URL. Not read once: a used or expired
  // one is dropped so the code box comes back, and scanning a fresh code
  // into the same tab only changes the fragment (no reload), so that is
  // listened for below.
  const [scannedCode, setScannedCode] = useState<string | null>(() => takeScannedCode())
  const [typedCode, setTypedCode] = useState('')
  const [screen, setScreen] = useState<Screen>(() => {
    if (scannedCode || !initial.token) return 'pair'
    if (initial.pending) return 'resume'
    return 'form'
  })
  const [message, setMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  // Seconds until the laptop answers pairing guesses from this phone again
  // (after a 429). Pair stays disabled until then; nothing retries on its own.
  const [pairLockedFor, setPairLockedFor] = useState(0)
  const [formError, setFormError] = useState<string | null>(null)
  const [pending, setPending] = useState<storage.PendingUpload | null>(initial.pending)
  // The form as last typed. Held here, not read once from storage, so a form
  // shown again (another match, or after a refusal) starts from what is
  // current rather than from what the page loaded with.
  const [draft, setDraft] = useState<Record<string, string> | null>(initial.draft)
  // Match or wall practice: the slider at the top of the form. Remembered,
  // so a phone used at the wall every day opens on Practice.
  const [mode, setMode] = useState<SendMode>(initial.mode === 'practice' ? 'practice' : 'match')
  const [practiceDraft, setPracticeDraft] = useState<Record<string, string> | null>(
    initial.practiceDraft,
  )
  const [result, setResult] = useState<storage.StagedResult | null>(initial.lastResult)
  const [recent, setRecent] = useState<SubmissionView[]>([])
  const [unreachable, setUnreachable] = useState(false)

  // Sending state.
  const [jobs, setJobs] = useState<UploadJob[]>([])
  const [progress, setProgress] = useState<UploadProgress | null>(null)
  const [phase, setPhase] = useState<'details' | 'files' | 'staging' | 'still_staging'>(
    'details',
  )
  // true: waiting for the network; 'reading': re-reading a file from the phone.
  const [waiting, setWaiting] = useState<boolean | 'reading'>(false)
  // Whether the page holds the screen on (a wake lock needs HTTPS; the
  // laptop's address is plain HTTP, so usually it cannot).
  const [screenHeld, setScreenHeld] = useState(true)
  const [sendError, setSendError] = useState<string | null>(null)
  // The file that failed verification, offered to be sent again from zero.
  const [failedSlot, setFailedSlot] = useState<string | null>(null)
  // The laptop could not read the export at all: sending it again would
  // fail the same way, so only starting over with another file is offered.
  const [exportRefused, setExportRefused] = useState(false)
  // The laptop refused /complete for want of the recording-consent tick (an
  // upload sent by an older phone page): ask for it here, send nothing again.
  const [consentLate, setConsentLate] = useState(false)
  const [consentTicked, setConsentTicked] = useState(false)
  // How long the page has been waiting on the laptop (the network, or a
  // staging that takes minutes), so a long wait says so rather than sit.
  const [waitSince, setWaitSince] = useState<{ key: string | null; at: number }>({
    key: null,
    at: 0,
  })
  const [clock, setClock] = useState(() => Date.now())
  // A discard waiting for the laptop's answer: Start over / Discard are
  // held back so a second tap does not send a second DELETE.
  const [discarding, setDiscarding] = useState(false)
  const cancelled = useRef(false)
  // True from the moment an upload starts until its send settles. A ref, not
  // state: several taps in one task all run before React re-renders, so only
  // a value written synchronously can stop the second from creating another
  // submission on the laptop.
  const sending = useRef(false)
  // The screen as last rendered, for the hashchange listener below.
  const screenRef = useRef<Screen>(screen)
  screenRef.current = screen

  // Resume state: which slots the laptop already holds in full.
  const [serverFiles, setServerFiles] = useState<SubmissionView['files']>([])
  const [resumeError, setResumeError] = useState<string | null>(null)

  // Bumped when the phone's connection comes or goes, so the laptop is asked
  // again: otherwise a "can't reach" banner stayed up after the Wi-Fi was back.
  const [connectionChanges, setConnectionChanges] = useState(0)

  useEffect(() => {
    function recheck() {
      setConnectionChanges((n) => n + 1)
    }
    window.addEventListener('online', recheck)
    window.addEventListener('offline', recheck)
    return () => {
      window.removeEventListener('online', recheck)
      window.removeEventListener('offline', recheck)
    }
  }, [])

  useEffect(() => {
    if (!token || screen === 'pair' || screen === 'sending') return
    // Only the latest check may set the banner: a slow failure from before
    // the connection came back must not put it up again over a success.
    let latest = true
    phoneApi
      .list(token)
      .then((all) => {
        if (!latest) return
        setUnreachable(false)
        setRecent(all.slice(-3).reverse())
      })
      .catch((error) => {
        if (!latest) return
        if (error instanceof PhoneApiError && error.status === 401) {
          forgetToken(
            'This phone was unpaired on the laptop. Pair it again to send matches.',
            token,
          )
        } else if (error instanceof NetworkError) {
          setUnreachable(true)
        }
      })
    return () => {
      latest = false
    }
    // On arriving at a screen and when the connection changes, not on every
    // state change.
  }, [token, screen, connectionChanges])

  useEffect(() => {
    if (screen !== 'resume' || !token || !pending?.submissionId) return
    fetchSubmission(token, pending.submissionId)
      .then((s) => setServerFiles(s.files))
      .catch((error) => {
        if (error instanceof PhoneApiError && error.status === 404) {
          setResumeError('The laptop no longer has this upload. Start it again.')
        }
      })
  }, [screen, token, pending])

  useEffect(() => {
    // A QR code scanned while this page is open lands in the same tab as a
    // new #code= fragment, which is a same-document navigation: nothing
    // re-mounts, so without this the page kept offering the old code. An
    // upload in progress is never interrupted - its code stays in the URL,
    // and a reload once it has finished picks it up.
    function onHashChange() {
      if (screenRef.current === 'sending') return
      const code = takeScannedCode()
      if (!code) return
      setScannedCode(code)
      setTypedCode('')
      setMessage(null)
      setScreen('pair')
    }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    if (pairLockedFor <= 0) return
    const timer = window.setTimeout(() => setPairLockedFor((left) => Math.max(0, left - 1)), 1000)
    return () => window.clearTimeout(timer)
  }, [pairLockedFor])

  /**
   * Drops the device token and goes back to pairing.
   *
   * @param why - What to tell the person.
   * @param revoked - The token the laptop refused, kept to send as
   *   `replaces` when pairing again (so this phone's uploads stay its own);
   *   null when the person unpaired here and wants a fresh start.
   */
  function forgetToken(why: string, revoked: string | null) {
    previousToken.current = revoked
    storage.save({ token: null, previousToken: revoked })
    setToken(null)
    setMessage(why)
    setScreen('pair')
  }

  async function pair(code: string) {
    if (pairLockedFor > 0) return
    const digits = code.replace(/\D/g, '')
    if (digits.length !== 8) {
      setMessage('The code is the 8 digits shown on the laptop.')
      return
    }
    setBusy(true)
    setMessage(null)
    try {
      // The token held now (if any) goes along, so the laptop drops the old
      // key instead of listing this phone twice.
      const paired = await phoneApi.pair(
        digits,
        deviceName.trim() || guessDeviceName(),
        token ?? previousToken.current,
      )
      previousToken.current = null
      storage.save({ token: paired.token, deviceName: paired.device_name, previousToken: null })
      setToken(paired.token)
      setDeviceName(paired.device_name)
      // The code is spent now: a later unpairing must show the code box,
      // not offer this code again.
      setScannedCode(null)
      if (pending && holdsFilesFor(pending)) {
        // Unpaired on the laptop mid-upload, and this page never closed: the
        // files are still here, so the upload carries straight on.
        send(pending, jobs, paired.token)
      } else {
        setScreen(pending ? 'resume' : 'form')
      }
    } catch (error) {
      if (error instanceof PhoneApiError && error.status === 429) {
        // Too many wrong codes: the laptop is not answering guesses for a
        // while. A refused guess does not use a code up, so a scanned code is
        // kept for when the wait is over; Pair is disabled until then and
        // nothing is retried on its own.
        setPairLockedFor(lockedSeconds(error))
        setMessage(describe(error))
      } else if (error instanceof PhoneApiError && error.status === 401) {
        // The code did not redeem: drop a scanned one so the code box comes
        // back and a new code can be typed (or scanned) without reloading.
        // The server answers a mistyped, a used and an expired code alike on
        // purpose, so the message names all three causes rather than guess,
        // and the code lifetime is the laptop's own, never assumed here.
        setScannedCode(null)
        setMessage(refusedCodeMessage(error))
      } else if (error instanceof NetworkError) {
        setMessage(
          "Can't reach the laptop. Check both are on the same Wi-Fi and Rally AI was started with --lan.",
        )
      } else {
        setMessage(describe(error))
      }
    } finally {
      setBusy(false)
    }
  }

  function unpair() {
    if (!window.confirm('Unpair this phone? You will need a new code from the laptop.')) return
    if (token) phoneApi.unpair(token).catch(() => {})
    forgetToken('Unpaired. Scan a new code on the laptop to pair again.', null)
  }

  /**
   * Whether this page still holds the files an unfinished upload needs.
   *
   * True only while the page has stayed open since the files were picked
   * (a reload loses them): every file being sent belongs to this upload.
   */
  function holdsFilesFor(upload: storage.PendingUpload): boolean {
    const wanted = new Set(upload.files.map((f) => f.slot))
    return jobs.length > 0 && jobs.every((job) => wanted.has(job.slot))
  }

  /**
   * Sends an upload's details (if not sent yet) and files, then stages it.
   *
   * @param upload - The upload as saved on this phone.
   * @param files - The files still to send.
   * @param auth - The device token to send with; the one held now unless
   *   pairing again has just replaced it (state updates arrive later).
   */
  async function send(
    upload: storage.PendingUpload,
    files: UploadJob[],
    auth: string | null = token,
  ) {
    // One send at a time: a second while the first is still going is ignored.
    if (!auth || sending.current) return
    sending.current = true
    try {
      await sendOnce(upload, files, auth)
    } finally {
      sending.current = false
    }
  }

  /**
   * The body of {@link send}, run only while it holds the one-at-a-time guard.
   *
   * @param upload - The upload as saved on this phone.
   * @param files - The files still to send.
   * @param auth - The device token to send with.
   */
  async function sendOnce(upload: storage.PendingUpload, files: UploadJob[], auth: string) {
    const token = auth
    cancelled.current = false
    setJobs(files)
    setProgress(null)
    setSendError(null)
    setFailedSlot(null)
    setExportRefused(false)
    setConsentLate(false)
    setWaiting(false)
    // While sending, the waiting banner is the one that speaks for the network.
    setUnreachable(false)
    setScreen('sending')
    const { release, held } = await keepAwake()
    setScreenHeld(held)
    let current = upload
    try {
      if (!current.submissionId) {
        setPhase('details')
        try {
          const created = await withRetry(
            () => phoneApi.create(token, current.idempotencyKey, current.metadata),
            setWaiting,
            () => cancelled.current,
          )
          current = { ...current, submissionId: created.submission_id }
          if (isPractice(current)) {
            storage.save({ pending: current, practiceDraft: null })
            setPracticeDraft(null)
          } else {
            storage.save({ pending: current, draft: null })
            setDraft(null)
          }
          setPending(current)
        } catch (error) {
          if (error instanceof PhoneApiError && error.status === 400) {
            // The server's validator refused a field: back to the form, nothing
            // created. The form stayed mounted (hidden) while sending, so what
            // was typed and the files picked are all still in it.
            storage.save({ pending: null })
            setPending(null)
            setFormError(error.message)
            setScreen('form')
            return
          }
          throw error
        }
      }
      const id = current.submissionId!
      let moved: UploadProgress | null = null
      for (let attempt = 0; attempt < 3; attempt += 1) {
        setPhase('files')
        const run = await uploadAll(token, id, files, {
          ...tuning(),
          onProgress: setProgress,
          onWaiting: setWaiting,
          isCancelled: () => cancelled.current,
        })
        if (attempt === 0) moved = run
        setPhase('staging')
        let staged: StagedSubmission
        try {
          // If the laptop is already staging this (an earlier request that
          // timed out here, or "Stage now" there), this waits it out and
          // asks again, so the answer carries the staged match's flags.
          staged = await completeWhenFree(
            token,
            id,
            setWaiting,
            () => cancelled.current,
            () => setPhase('still_staging'),
          )
        } catch (error) {
          // 409 "still waiting on bytes": something went missing; look again.
          if (
            !cancelled.current &&
            error instanceof PhoneApiError &&
            error.status === 409 &&
            !isAlreadyStaging(error) &&
            error.body?.consent !== 'missing' &&
            attempt < 2
          ) {
            continue
          }
          throw error
        }
        const flags = flagCount(staged)
        const practice = isPractice(current)
        const done: storage.StagedResult = {
          opponent: practice ? 'Wall practice' : String(current.metadata.opponent ?? ''),
          date: String(current.metadata.date ?? ''),
          jsonFilename: staged.json_filename ?? '',
          // Unknown when the reply did not carry the flags (a retry that
          // found the match already staged): null, never 0 - 0 would read
          // as "nothing was flagged" for a match that may have flags.
          flags: flags ?? null,
          // Finalize also waits on the "Games & sets" step; null when the
          // reply did not carry the count, so the line is left out.
          gamesRemaining: knownCount(staged.games_remaining),
          notes: [...(staged.upload_notes ?? []), ...(staged.import_notes ?? [])],
          resumedBytes: moved?.alreadyThere ?? 0,
          // The laptop's own record of what it verified, not the phone's belief.
          verified: (staged.manifest?.files ?? []).map((f) => ({
            name: f.slot,
            sha256: f.staged_sha256,
            bytes: f.bytes,
          })),
          tracking: Boolean(staged.tracking),
          practice,
        }
        storage.clearHashes(id)
        storage.save({ pending: null, lastResult: done })
        setPending(null)
        setResult(done)
        setScreen('done')
        return
      }
    } catch (error) {
      if (error instanceof PhoneApiError && error.status === 401) {
        forgetToken(
          'This phone was unpaired on the laptop. Pair it again - the upload will carry on.',
          auth,
        )
        return
      }
      if (cancelled.current) {
        setScreen('resume')
        return
      }
      if (error instanceof IntegrityFailure) setFailedSlot(error.slot)
      if (
        error instanceof PhoneApiError &&
        error.status === 400 &&
        error.body?.export === 'unreadable'
      ) {
        setExportRefused(true)
      }
      if (error instanceof PhoneApiError && error.body?.consent === 'missing') {
        setConsentTicked(false)
        setConsentLate(true)
      }
      setSendError(describe(error))
    } finally {
      release()
      setWaiting(false)
    }
  }

  function startNew(metadata: Metadata, exports: File[], videos: File[]) {
    // A repeated submit while an upload is already going (taps faster than a
    // re-render) would mint a new idempotency key and a second submission.
    if (sending.current) return
    setFormError(null)
    const files = [...exports, ...videos]
    const slots = slotNames(files)
    const upload: storage.PendingUpload = {
      idempotencyKey: randomKey(),
      submissionId: null,
      metadata,
      files: files.map((file, i) => ({ slot: slots[i], name: file.name, size: file.size })),
      startedAt: new Date().toISOString(),
    }
    // Saved before the first byte leaves: the details typed at the court
    // are the irreplaceable part, and survive a page the phone throws away.
    storage.save({ pending: upload })
    setPending(upload)
    send(
      upload,
      files.map((file, i) => ({ slot: slots[i], file })),
    )
  }

  function resumeWith(picked: File[]) {
    if (!pending) return
    setResumeError(null)
    // Only a file the laptop has verified can be left out: one that merely
    // arrived in full still has to be read here to check its SHA-256.
    const complete = new Set(serverFiles.filter((f) => f.verified).map((f) => f.slot))
    const matched: UploadJob[] = []
    const unmatched: string[] = []
    const taken = new Set<File>()
    for (const want of pending.files) {
      if (complete.has(want.slot)) continue
      let file = picked.find((f) => !taken.has(f) && f.name === want.name && f.size === want.size)
      if (!file) {
        // The Photos picker may hand the same video back under another name
        // on a second pick (a temporary copy's name). A recording's exact
        // byte count is as good as unique among the files picked, and
        // nothing is trusted on it alone: every chunk and the whole file
        // are still checked by SHA-256 (see below), so a different file is refused.
        const sameSize = picked.filter((f) => !taken.has(f) && f.size === want.size)
        if (sameSize.length === 1) {
          const [found] = sameSize
          // Taken under the original name (no bytes are copied). Its saved
          // hash progress is dropped, though: carrying it on would hash the
          // laptop's earlier bytes as if they were this file's, so a
          // different video of the same size could pass. Read from the start
          // instead (only the missing bytes are sent), the laptop's
          // whole-file check proves it is the same file.
          if (pending.submissionId) storage.saveHash(pending.submissionId, want.slot, null)
          file = new File([found], want.name, {
            type: found.type,
            lastModified: found.lastModified,
          })
          taken.add(found)
        }
      } else {
        taken.add(file)
      }
      if (file) matched.push({ slot: want.slot, file })
      else unmatched.push(want.name)
    }
    if (unmatched.length > 0) {
      setResumeError(
        `Still need the same ${unmatched.length === 1 ? 'file' : 'files'}: ${unmatched.join(', ')}. ` +
          'Pick the originals - the same size as before.',
      )
      return
    }
    send(pending, matched)
  }

  /** Gives the laptop the consent tick for this upload, then stages it (nothing is re-sent). */
  async function confirmConsent() {
    if (!token || !pending?.submissionId || !consentTicked) return
    try {
      await phoneApi.consent(token, pending.submissionId)
    } catch (error) {
      setSendError(describe(error))
      return
    }
    const confirmed = {
      ...pending,
      metadata: { ...pending.metadata, recording_consent: 'yes' },
    }
    storage.save({ pending: confirmed })
    setPending(confirmed)
    send(confirmed, jobs)
  }

  /** Drops the file that failed verification on the laptop and sends it again from zero. */
  async function resendFailed() {
    if (!token || !pending?.submissionId || !failedSlot) return
    try {
      await phoneApi.resetFile(token, pending.submissionId, failedSlot)
    } catch (error) {
      if (!(error instanceof PhoneApiError && error.status === 404)) {
        setSendError(describe(error))
        return
      }
    }
    storage.saveHash(pending.submissionId, failedSlot, null)
    send(pending, jobs)
  }

  /**
   * Drops this upload on the laptop and goes back to the form.
   *
   * The phone's local copy of the upload is cleared only once the laptop
   * has not refused: while the laptop is staging this upload it answers
   * 409 `staging: "in_progress"`, and the phone then says so and keeps it.
   *
   * @param ask - Confirm first. Not asked after the laptop refused the
   *   export, where nothing worth keeping was staged.
   */
  async function discard(ask = true) {
    if (discarding) return
    if (ask && !window.confirm('Stop this upload and remove it from the laptop?')) return
    if (token && pending?.submissionId) {
      setDiscarding(true)
      try {
        await phoneApi.discard(token, pending.submissionId)
      } catch (error) {
        if (isAlreadyStaging(error)) {
          // The laptop is staging this upload right now (a /complete from
          // this phone, or "Stage now" on the laptop) and refused the
          // delete: nothing was removed and staging carries on. Saying
          // "dropped" here was wrong, and clearing the upload here would
          // leave the phone with no way back to it.
          const message =
            'The laptop is already staging this match, so it can’t be removed from this ' +
            'phone now. Check the laptop: once staging finishes the match is on Overview, ' +
            'under “Staged, not yet loaded” (or, for a video sent without an export, ' +
            'under “Tracking from video”), and can be removed there.'
          if (screen === 'resume') setResumeError(message)
          else setSendError(message)
          return
        }
        // Anything else stays best effort, as before: the laptop's inbox
        // can still drop an upload the phone could not reach.
      } finally {
        setDiscarding(false)
      }
      storage.clearHashes(pending.submissionId)
    }
    setExportRefused(false)
    storage.save({ pending: null })
    setPending(null)
    setScreen('form')
  }

  const waitKey =
    screen !== 'sending' || sendError
      ? null
      : waiting === true
        ? 'network'
        : phase === 'staging' || phase === 'still_staging'
          ? 'staging'
          : null
  // A new kind of wait starts its own count (set while rendering: derived
  // from waitKey, React's pattern for state that follows another value).
  if (waitSince.key !== waitKey) {
    const at = Date.now()
    setWaitSince({ key: waitKey, at })
    setClock(at)
  }
  useEffect(() => {
    if (!waitKey) return
    const timer = window.setInterval(() => setClock(Date.now()), 5000)
    return () => window.clearInterval(timer)
  }, [waitKey])
  const waitedMinutes = waitSince.key ? Math.floor((clock - waitSince.at) / 60_000) : 0

  const totalBytes = jobs.reduce((sum, job) => sum + job.file.size, 0)
  const sentBytes = progress
    ? jobs.reduce((sum, job) => sum + (progress.sent[job.slot] ?? 0), 0)
    : 0

  return (
    <div className="m-page">
      <Header deviceName={token ? deviceName : null} onUnpair={token ? unpair : undefined} />

      {unreachable && screen !== 'pair' && screen !== 'sending' && (
        <p className="m-banner mt-5" role="status" data-testid="unreachable-banner">
          {screen === 'done'
            ? 'Can’t reach the laptop right now. This match is already staged there.'
            : screen === 'resume'
              ? 'Can’t reach the laptop right now. Your details are saved; carry on once the laptop is back on this Wi-Fi.'
              : 'Can’t reach the laptop right now. You can still fill in the match; it sends when the laptop is back on this Wi-Fi.'}
        </p>
      )}

      <main className="mt-8">
        {screen === 'pair' && (
          <section className="space-y-6" data-testid="pair-screen">
            <div>
              <p className="eyebrow">Same Wi-Fi as the laptop</p>
              <h1 className="m-title mt-2">Pair this phone</h1>
            </div>
            {scannedCode ? (
              <p className="text-[16px] leading-relaxed">
                Code <span className="num">{spacedCode(scannedCode)}</span> from Rally AI on your
                laptop. Pairing lets this phone send matches to it.
              </p>
            ) : (
              <>
                <p className="text-[15px] leading-relaxed text-[var(--color-dim)]">
                  On the laptop, open Rally AI&rsquo;s Overview and press{' '}
                  <strong className="font-medium text-[var(--color-ink)]">Pair a phone</strong>.
                  Scan the QR code with this phone&rsquo;s camera &mdash; or type the 8-digit
                  code here.
                </p>
                <label className="block">
                  <span className="field-label">Pairing code</span>
                  <input
                    className="field num text-center tracking-[0.2em]"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    maxLength={9}
                    placeholder="0000 0000"
                    data-testid="code-input"
                    value={typedCode}
                    onChange={(e) => setTypedCode(e.target.value)}
                  />
                </label>
              </>
            )}
            <label className="block">
              <span className="field-label">Call this phone</span>
              <input
                className="field"
                data-testid="device-name"
                value={deviceName}
                maxLength={40}
                onChange={(e) => setDeviceName(e.target.value)}
              />
            </label>
            {message && (
              <p className="text-[15px]" style={{ color: 'var(--color-loss)' }} role="alert">
                {message}
              </p>
            )}
            <button
              type="button"
              className="btn w-full"
              data-testid="pair-button"
              disabled={busy || pairLockedFor > 0}
              onClick={() => pair(scannedCode ?? typedCode)}
            >
              {busy
                ? 'Pairing…'
                : pairLockedFor > 0
                  ? `Wait ${minutesAndSeconds(pairLockedFor)}`
                  : token
                    ? 'Pair again'
                    : 'Pair this phone'}
            </button>
            <p className="text-[12px] leading-relaxed text-[var(--color-dim)]">
              The laptop keeps a key for this phone until you unpair it there or here. Only
              pair on your own Wi-Fi.
            </p>
          </section>
        )}

        {/* Kept mounted (hidden) while sending: if the laptop refuses a field,
            the form comes back exactly as it was, picked files included -
            a browser cannot hand files back to a form that was thrown away. */}
        {(screen === 'form' || screen === 'sending') && (
          <div hidden={screen === 'sending'} data-testid="form-screen">
            {result && (
              <p className="m-banner mb-7" role="status">
                Last sent: {result.opponent} &middot; <span className="num">{result.date}</span>{' '}
                &mdash;{' '}
                {result.practice ? 'on the laptop, waiting for Start.' : 'on the laptop, waiting for review.'}
              </p>
            )}
            <div className="mb-8">
              <ModeToggle
                mode={mode}
                onChange={(next) => {
                  storage.save({ mode: next })
                  setFormError(null)
                  setMode(next)
                }}
              />
            </div>
            {mode === 'practice' ? (
              <PracticeForm
                draft={practiceDraft}
                error={formError}
                onDraft={(typed) => {
                  storage.save({ practiceDraft: typed })
                  setPracticeDraft(typed)
                }}
                onSubmit={startNew}
              />
            ) : (
              <MatchForm
                draft={draft}
                error={formError}
                onDraft={(typed) => {
                  storage.save({ draft: typed })
                  setDraft(typed)
                }}
                onSubmit={startNew}
              />
            )}
            {recent.length > 0 && (
              <section className="mt-12 border-t border-[var(--color-line)] pt-5">
                <p className="eyebrow">On the laptop</p>
                <ul className="mt-3 space-y-2">
                  {recent.map((s) => (
                    <li key={s.submission_id} className="flex justify-between gap-3 text-[14px]">
                      <span className="min-w-0 truncate">
                        {uploadTitle(s.metadata)}{' '}
                        <span className="num text-[12px] text-[var(--color-dim)]">
                          {String(s.metadata.date ?? '')}
                        </span>
                      </span>
                      <span className="eyebrow shrink-0">{STATE_TEXT[s.state] ?? s.state}</span>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </div>
        )}

        {screen === 'sending' && (
          <section className="space-y-6" data-testid="sending-screen">
            <div>
              <p className="eyebrow">Sending</p>
              <h1 className="m-title mt-2">
                {exportRefused
                  ? 'That file isn’t a match export'
                  : phase === 'details'
                    ? 'Sending the details…'
                    : phase === 'files'
                      ? 'Uploading…'
                      : phase === 'still_staging'
                        ? 'Still staging on the laptop…'
                        : 'Verifying and staging on the laptop…'}
              </h1>
            </div>
            {(phase === 'staging' || phase === 'still_staging') && !sendError && (
              <p className="text-[13px] leading-relaxed text-[var(--color-dim)]" data-testid="staging-note">
                The laptop checks every byte and puts the files in place &mdash; a few minutes
                for a long recording. Keep this page open; it says here when it is done.
              </p>
            )}
            {waitKey && waitedMinutes >= 1 && (
              <p className="m-banner" role="status" data-testid="wait-elapsed">
                {waitedMinutes} min so far.{' '}
                {waitKey === 'network'
                  ? 'Check the phone is on the laptop’s Wi-Fi, the laptop is awake, and Rally AI is still running there.'
                  : waitedMinutes >= 10
                    ? 'If it has been a long while, check the laptop is awake and Rally AI is still running; this upload is listed on its Overview under “From your phone”.'
                    : 'Nothing needs sending again.'}
              </p>
            )}
            {phase === 'still_staging' && (
              <p className="m-banner" role="status" data-testid="still-staging">
                The laptop is already staging this upload, which can take minutes for a long
                recording. This page checks back by itself; nothing needs sending again.
              </p>
            )}
            {waiting === 'reading' && (
              <p className="m-banner" role="status" data-testid="waiting-banner">
                Reading the file from the phone again &mdash; the phone let go of it for a
                moment. It carries on by itself; nothing sent so far is lost.
              </p>
            )}
            {waiting === true && (
              <p className="m-banner" role="status" data-testid="waiting-banner">
                Waiting for the network &mdash; it carries on by itself when the laptop is
                reachable again. Nothing sent so far is lost.
              </p>
            )}
            <div>
              <ProgressBar value={sentBytes} total={totalBytes} label="Upload progress" />
              <p className="num mt-2 text-[13px] text-[var(--color-dim)]">
                {formatBytes(sentBytes)} of {formatBytes(totalBytes)}
              </p>
            </div>
            <ul className="space-y-4">
              {jobs.map((job) => (
                <li key={job.slot}>
                  <div className="flex justify-between gap-3 text-[14px]">
                    <span className="min-w-0 truncate">{job.file.name}</span>
                    <span className="num shrink-0 text-[12px] text-[var(--color-dim)]">
                      {formatBytes(progress?.sent[job.slot] ?? 0)} / {formatBytes(job.file.size)}
                    </span>
                  </div>
                  <div className="mt-2">
                    <ProgressBar
                      value={progress?.sent[job.slot] ?? 0}
                      total={job.file.size}
                      label={`Upload of ${job.file.name}`}
                    />
                  </div>
                  <FileCheck job={job} progress={progress} failed={failedSlot === job.slot} />
                </li>
              ))}
            </ul>
            {sendError ? (
              <div className="space-y-4">
                <p
                  className="text-[15px]"
                  style={{ color: 'var(--color-loss)' }}
                  role="alert"
                  data-testid="send-error"
                >
                  {sendError}
                </p>
                {!consentLate && !exportRefused && !SAYS_WHAT_TO_DO.test(sendError) && (
                  <p className="text-[14px] leading-relaxed" data-testid="send-next-step">
                    {failedSlot
                      ? 'Press Send again: the file is read from the start. If it fails the same way, open it in Photos so it finishes downloading, then send it again.'
                      : 'Press Try again: only what the laptop is still missing is sent. If the same message comes back, check the laptop: this upload is listed on its Overview under “From your phone”.'}
                  </p>
                )}
                {consentLate ? (
                  <div className="space-y-4" data-testid="consent-late">
                    <label className="m-consent">
                      <input
                        type="checkbox"
                        checked={consentTicked}
                        onChange={(e) => setConsentTicked(e.target.checked)}
                      />
                      <span>
                        {pending && isPractice(pending)
                          ? 'Only I am in the video, or anyone else filmed agreed to being recorded.'
                          : 'The other player agreed to being recorded.'}
                      </span>
                    </label>
                    <button
                      type="button"
                      className="btn w-full"
                      data-testid="consent-confirm"
                      disabled={!consentTicked}
                      onClick={confirmConsent}
                    >
                      Confirm
                    </button>
                  </div>
                ) : exportRefused ? (
                  <>
                    <p className="text-[14px] leading-relaxed" data-testid="export-refused">
                      Sending it again won&rsquo;t help. Start over and pick the match&rsquo;s
                      SwingVision export (.xlsx) &mdash; the details you typed are kept.
                    </p>
                    <button
                      type="button"
                      className="btn w-full"
                      data-testid="start-over"
                      disabled={discarding}
                      onClick={() => discard(false)}
                    >
                      Start over
                    </button>
                  </>
                ) : failedSlot ? (
                  <button
                    type="button"
                    className="btn w-full"
                    data-testid="resend-file"
                    onClick={resendFailed}
                  >
                    Send {jobs.find((j) => j.slot === failedSlot)?.file.name ?? failedSlot} again
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn w-full"
                    onClick={() => pending && send(pending, jobs)}
                  >
                    Try again
                  </button>
                )}
                {!exportRefused && (
                  <button
                    type="button"
                    className="btn btn-ghost w-full"
                    data-testid="send-start-over"
                    disabled={discarding}
                    onClick={() => discard()}
                  >
                    Start over
                  </button>
                )}
              </div>
            ) : (
              <>
                <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
                  Keep this page open and the screen on until it finishes. If the phone locks or
                  the Wi-Fi drops, it picks up where it stopped.
                </p>
                {!screenHeld && (
                  <p className="m-banner text-[13px] leading-relaxed" data-testid="screen-lock-note">
                    This page can&rsquo;t keep the screen on over the laptop&rsquo;s Wi-Fi link,
                    and a locked phone pauses the upload. For a long video, set Auto-Lock to
                    Never until it finishes: Settings &gt; Display &amp; Brightness &gt; Auto-Lock.
                  </p>
                )}
                <button
                  type="button"
                  className="btn btn-ghost w-full"
                  onClick={() => {
                    cancelled.current = true
                  }}
                >
                  Pause
                </button>
              </>
            )}
          </section>
        )}

        {screen === 'resume' && pending && (
          <section className="space-y-6" data-testid="resume-screen">
            <div>
              <p className="eyebrow">
                {holdsFilesFor(pending) ? 'Upload paused' : 'Upload interrupted'}
              </p>
              <h1 className="m-title mt-2">
                {pending && isPractice(pending)
                  ? 'Wall practice'
                  : String(pending.metadata.opponent ?? 'Your match')}
              </h1>
              <p className="num mt-1 text-[13px] text-[var(--color-dim)]">
                {String(pending.metadata.date ?? '')}
              </p>
            </div>
            {holdsFilesFor(pending) ? (
              <p className="text-[15px] leading-relaxed" data-testid="resume-held">
                The details are saved and this page still has the files. Carry on picks up from
                where it stopped rather than starting over.
              </p>
            ) : (
              <p className="text-[15px] leading-relaxed" data-testid="resume-reselect">
                The details are saved. The phone can&rsquo;t keep hold of the files once the page
                closes, so pick the same ones again &mdash; it carries on from where it stopped
                rather than starting over.
              </p>
            )}
            <ul className="space-y-2">
              {pending.files.map((f) => {
                const held = serverFiles.find((s) => s.slot === f.slot)
                return (
                  <li key={f.slot} className="flex justify-between gap-3 text-[14px]">
                    <span className="min-w-0 truncate">{f.name}</span>
                    <span className="num shrink-0 text-[12px] text-[var(--color-dim)]">
                      {held?.verified
                        ? `verified: ${shortSha(held.server_sha256)}`
                        : held?.complete
                          ? 'on the laptop, not yet checked'
                          : held
                          ? `${formatBytes(held.received_bytes)} of ${formatBytes(f.size)}`
                          : formatBytes(f.size)}
                    </span>
                  </li>
                )
              })}
            </ul>
            {holdsFilesFor(pending) && (
              <button
                type="button"
                className="btn w-full"
                data-testid="resume-carry-on"
                onClick={() => send(pending, jobs)}
              >
                Carry on
              </button>
            )}
            <label className={holdsFilesFor(pending) ? 'btn btn-ghost w-full' : 'btn w-full'}>
              Pick the files again
              <input
                type="file"
                multiple
                data-testid="resume-input"
                accept=".xlsx,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,video/*"
                className="sr-only"
                onChange={(e) => resumeWith(Array.from(e.target.files ?? []))}
              />
            </label>
            {pending.files.every((f) => serverFiles.find((s) => s.slot === f.slot)?.verified) &&
              pending.files.length > 0 && (
                <button
                  type="button"
                  className="btn w-full"
                  onClick={() => resumeWith([])}
                  data-testid="resume-finish"
                >
                  Everything arrived &mdash; finish
                </button>
              )}
            {!pending.submissionId && (
              <p className="text-[13px] text-[var(--color-dim)]">
                The details haven&rsquo;t reached the laptop yet either; they go first.
              </p>
            )}
            {resumeError && (
              <p className="text-[15px]" style={{ color: 'var(--color-loss)' }} role="alert">
                {resumeError}
              </p>
            )}
            <button
              type="button"
              className="btn btn-ghost w-full"
              data-testid="resume-discard"
              disabled={discarding}
              onClick={() => discard()}
            >
              Discard this upload
            </button>
          </section>
        )}

        {screen === 'done' && result && (
          <section className="space-y-6" data-testid="upload-done">
            <div>
              <p className="eyebrow" style={{ color: 'var(--color-win)' }}>
                {result.practice
                  ? 'On the laptop, ready to track'
                  : result.tracking
                    ? 'On the laptop, ready to track'
                    : 'Staged on the laptop'}
              </p>
              <h1 className="m-title mt-2">
                {result.opponent} &middot;{' '}
                <span className="num m-date" data-testid="done-date">
                  {result.date}
                </span>
              </h1>
            </div>
            {result.practice ? (
              <p className="text-[16px] leading-relaxed" data-testid="practice-on-laptop">
                The practice video is on the laptop. Press Start under &ldquo;Wall
                practice&rdquo; on its Overview to track it &mdash; a short first run (the first
                few minutes) is quickest. It is just for a look and never counts towards your
                statistics.
              </p>
            ) : result.tracking ? (
              <p className="text-[16px] leading-relaxed" data-testid="ready-to-track">
                The video is on the laptop. Press Start under &ldquo;Tracking from video&rdquo;
                on its Overview when it can be left to run &mdash; tracking takes hours, and the
                points come back for your review when it finishes.
              </p>
            ) : (
            <p className="text-[16px] leading-relaxed">
              {(() => {
                const flags = knownCount(result.flags)
                if (flags === null) {
                  return 'Points flagged for review: unknown - check the laptop before the match counts.'
                }
                if (flags > 0) {
                  return `${flags} point${flags === 1 ? '' : 's'} need your review on the laptop before the match counts.`
                }
                // No flagged points, but finalize still waits on open games.
                return (knownCount(result.gamesRemaining) ?? 0) > 0
                  ? 'No points were flagged.'
                  : 'Nothing was flagged. Finalize it on the laptop to load it into your stats.'
              })()}{' '}
              Open Overview there &mdash; it&rsquo;s under &ldquo;From your phone&rdquo;.
            </p>
            )}
            {gamesLine(result.gamesRemaining) !== null && (
              <p className="text-[16px] leading-relaxed" data-testid="games-remaining">
                {gamesLine(result.gamesRemaining)}
              </p>
            )}
            {result.verified && result.verified.length > 0 && (
              <ul className="space-y-2" data-testid="verified-files">
                {result.verified.map((file) => (
                  <li key={file.name} className="text-[14px]">
                    <span className="block min-w-0 break-all">{file.name}</span>
                    <span className="num text-[12px]" style={{ color: 'var(--color-win)' }}>
                      verified: {shortSha(file.sha256)}, {file.bytes.toLocaleString()} bytes
                    </span>
                  </li>
                ))}
              </ul>
            )}
            {result.resumedBytes > 0 && (
              <p className="text-[14px] text-[var(--color-dim)]">
                {formatBytes(result.resumedBytes)} was already on the laptop, so the upload
                carried on from there.
              </p>
            )}
            {result.notes.length > 0 && (
              // The import notes are written for the review on the laptop, so on
              // the phone they stay folded away behind a count (closed by default).
              <details
                className="border-t border-[var(--color-line)] pt-4"
                data-testid="upload-notes"
              >
                <summary className="cursor-pointer text-[14px]">
                  {result.notes.length} note{result.notes.length === 1 ? '' : 's'} to look at on
                  the laptop
                </summary>
                <ul className="mt-3 space-y-2">
                  {result.notes.map((note) => (
                    <li
                      key={note}
                      className="break-words text-[13px] leading-relaxed text-[var(--color-dim)]"
                    >
                      {note}
                    </li>
                  ))}
                </ul>
              </details>
            )}
            <button
              type="button"
              className="btn w-full"
              onClick={() => {
                setFormError(null)
                setScreen('form')
              }}
            >
              {result.practice ? 'Send something else' : 'Add another match'}
            </button>
          </section>
        )}
      </main>
    </div>
  )
}

