import { useEffect, useRef, useState } from 'react'
import { formatBytes, shortSha, spacedCode, type SubmissionView } from '../companion/types'
import { NetworkError, PhoneApiError, phoneApi, withRetry } from './client'
import { randomKey, slotNames } from './files'
import MatchForm, { type Metadata } from './MatchForm'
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

function describe(error: unknown): string {
  if (error instanceof PhoneApiError || error instanceof NetworkError) return error.message
  return error instanceof Error ? error.message : 'Something went wrong.'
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
  const [deviceName, setDeviceName] = useState<string>(initial.deviceName ?? guessDeviceName())
  const [scannedCode] = useState<string | null>(() => takeScannedCode())
  const [typedCode, setTypedCode] = useState('')
  const [screen, setScreen] = useState<Screen>(() => {
    if (scannedCode || !initial.token) return 'pair'
    if (initial.pending) return 'resume'
    return 'form'
  })
  const [message, setMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [formError, setFormError] = useState<string | null>(null)
  const [pending, setPending] = useState<storage.PendingUpload | null>(initial.pending)
  const [result, setResult] = useState<storage.StagedResult | null>(initial.lastResult)
  const [recent, setRecent] = useState<SubmissionView[]>([])
  const [unreachable, setUnreachable] = useState(false)

  // Sending state.
  const [jobs, setJobs] = useState<UploadJob[]>([])
  const [progress, setProgress] = useState<UploadProgress | null>(null)
  const [phase, setPhase] = useState<'details' | 'files' | 'staging'>('details')
  const [waiting, setWaiting] = useState(false)
  const [sendError, setSendError] = useState<string | null>(null)
  // The file that failed verification, offered to be sent again from zero.
  const [failedSlot, setFailedSlot] = useState<string | null>(null)
  const cancelled = useRef(false)

  // Resume state: which slots the laptop already holds in full.
  const [serverFiles, setServerFiles] = useState<SubmissionView['files']>([])
  const [resumeError, setResumeError] = useState<string | null>(null)

  useEffect(() => {
    if (!token || screen === 'pair' || screen === 'sending') return
    phoneApi
      .list(token)
      .then((all) => {
        setUnreachable(false)
        setRecent(all.slice(-3).reverse())
      })
      .catch((error) => {
        if (error instanceof PhoneApiError && error.status === 401) {
          forgetToken('This phone was unpaired on the laptop. Pair it again to send matches.')
        } else if (error instanceof NetworkError) {
          setUnreachable(true)
        }
      })
    // Only on arriving at a screen, not on every state change.
  }, [token, screen])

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

  function forgetToken(why: string) {
    storage.save({ token: null })
    setToken(null)
    setMessage(why)
    setScreen('pair')
  }

  async function pair(code: string) {
    const digits = code.replace(/\D/g, '')
    if (digits.length !== 8) {
      setMessage('The code is the 8 digits shown on the laptop.')
      return
    }
    setBusy(true)
    setMessage(null)
    try {
      const paired = await phoneApi.pair(digits, deviceName.trim() || guessDeviceName())
      storage.save({ token: paired.token, deviceName: paired.device_name })
      setToken(paired.token)
      setDeviceName(paired.device_name)
      setScreen(pending ? 'resume' : 'form')
    } catch (error) {
      if (error instanceof PhoneApiError && error.status === 401) {
        setMessage('That code has expired or was already used. Make a new one on the laptop.')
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
    forgetToken('Unpaired. Scan a new code on the laptop to pair again.')
  }

  async function send(upload: storage.PendingUpload, files: UploadJob[]) {
    if (!token) return
    cancelled.current = false
    setJobs(files)
    setProgress(null)
    setSendError(null)
    setFailedSlot(null)
    setWaiting(false)
    // While sending, the waiting banner is the one that speaks for the network.
    setUnreachable(false)
    setScreen('sending')
    const release = await keepAwake()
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
          storage.save({ pending: current, draft: null })
          setPending(current)
        } catch (error) {
          if (error instanceof PhoneApiError && error.status === 400) {
            // The server's validator refused a field: back to the form, nothing created.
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
        try {
          const staged = await withRetry(
            () => phoneApi.complete(token, id),
            setWaiting,
            () => cancelled.current,
          )
          const done: storage.StagedResult = {
            opponent: String(current.metadata.opponent ?? ''),
            date: String(current.metadata.date ?? ''),
            jsonFilename: staged.json_filename ?? '',
            flags: Array.isArray(staged.flags) ? staged.flags.length : 0,
            notes: [...(staged.upload_notes ?? []), ...(staged.import_notes ?? [])],
            resumedBytes: moved?.alreadyThere ?? 0,
            // The laptop's own record of what it verified, not the phone's belief.
            verified: (staged.manifest?.files ?? []).map((f) => ({
              name: f.slot,
              sha256: f.staged_sha256,
              bytes: f.bytes,
            })),
          }
          storage.clearHashes(id)
          storage.save({ pending: null, lastResult: done })
          setPending(null)
          setResult(done)
          setScreen('done')
          return
        } catch (error) {
          // 409 "still waiting on bytes": something went missing; look again.
          if (error instanceof PhoneApiError && error.status === 409 && attempt < 2) continue
          throw error
        }
      }
    } catch (error) {
      if (error instanceof PhoneApiError && error.status === 401) {
        forgetToken('This phone was unpaired on the laptop. Pair it again - the upload will carry on.')
        return
      }
      if (cancelled.current) {
        setScreen('resume')
        return
      }
      if (error instanceof IntegrityFailure) setFailedSlot(error.slot)
      setSendError(describe(error))
    } finally {
      release()
      setWaiting(false)
    }
  }

  function startNew(metadata: Metadata, exports: File[], videos: File[]) {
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
    for (const want of pending.files) {
      if (complete.has(want.slot)) continue
      const file = picked.find((f) => f.name === want.name && f.size === want.size)
      if (file) matched.push({ slot: want.slot, file })
      else unmatched.push(want.name)
    }
    if (unmatched.length > 0) {
      setResumeError(
        `Still need the same ${unmatched.length === 1 ? 'file' : 'files'}: ${unmatched.join(', ')}. ` +
          'Pick the originals - same name, same size.',
      )
      return
    }
    send(pending, matched)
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

  function discard() {
    if (!window.confirm('Stop this upload and remove it from the laptop?')) return
    if (token && pending?.submissionId) {
      phoneApi.discard(token, pending.submissionId).catch(() => {})
      storage.clearHashes(pending.submissionId)
    }
    storage.save({ pending: null })
    setPending(null)
    setScreen('form')
  }

  const totalBytes = jobs.reduce((sum, job) => sum + job.file.size, 0)
  const sentBytes = progress
    ? jobs.reduce((sum, job) => sum + (progress.sent[job.slot] ?? 0), 0)
    : 0

  return (
    <div className="m-page">
      <Header deviceName={token ? deviceName : null} onUnpair={token ? unpair : undefined} />

      {unreachable && screen !== 'pair' && screen !== 'sending' && (
        <p className="m-banner mt-5" role="status">
          Can&rsquo;t reach the laptop right now. You can still fill in the match; it sends when
          the laptop is back on this Wi-Fi.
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
              disabled={busy}
              onClick={() => pair(scannedCode ?? typedCode)}
            >
              {busy ? 'Pairing…' : token ? 'Pair again' : 'Pair this phone'}
            </button>
            <p className="text-[12px] leading-relaxed text-[var(--color-dim)]">
              The laptop keeps a key for this phone until you unpair it there or here. Only
              pair on your own Wi-Fi.
            </p>
          </section>
        )}

        {screen === 'form' && (
          <>
            {result && (
              <p className="m-banner mb-7" role="status">
                Last sent: {result.opponent} &middot; <span className="num">{result.date}</span>{' '}
                &mdash; on the laptop, waiting for review.
              </p>
            )}
            <MatchForm
              draft={initial.draft}
              error={formError}
              onDraft={(draft) => storage.save({ draft })}
              onSubmit={startNew}
            />
            {recent.length > 0 && (
              <section className="mt-12 border-t border-[var(--color-line)] pt-5">
                <p className="eyebrow">On the laptop</p>
                <ul className="mt-3 space-y-2">
                  {recent.map((s) => (
                    <li key={s.submission_id} className="flex justify-between gap-3 text-[14px]">
                      <span className="min-w-0 truncate">
                        {String(s.metadata.opponent ?? '')}{' '}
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
          </>
        )}

        {screen === 'sending' && (
          <section className="space-y-6" data-testid="sending-screen">
            <div>
              <p className="eyebrow">Sending</p>
              <h1 className="m-title mt-2">
                {phase === 'details'
                  ? 'Sending the details…'
                  : phase === 'files'
                    ? 'Uploading…'
                    : 'Verifying and staging on the laptop…'}
              </h1>
            </div>
            {waiting && (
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
                {failedSlot ? (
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
                <button type="button" className="btn btn-ghost w-full" onClick={discard}>
                  Start over
                </button>
              </div>
            ) : (
              <>
                <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
                  Keep this page open and the screen on until it finishes. If the phone locks or
                  the Wi-Fi drops, it picks up where it stopped.
                </p>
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
              <p className="eyebrow">Upload interrupted</p>
              <h1 className="m-title mt-2">
                {String(pending.metadata.opponent ?? 'Your match')}
              </h1>
              <p className="num mt-1 text-[13px] text-[var(--color-dim)]">
                {String(pending.metadata.date ?? '')}
              </p>
            </div>
            <p className="text-[15px] leading-relaxed">
              The details are saved. The phone can&rsquo;t keep hold of the files once the page
              closes, so pick the same ones again &mdash; it carries on from where it stopped
              rather than starting over.
            </p>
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
            {jobs.length > 0 && (
              <button
                type="button"
                className="btn w-full"
                data-testid="resume-carry-on"
                onClick={() => send(pending, jobs)}
              >
                Carry on
              </button>
            )}
            <label className={jobs.length > 0 ? 'btn btn-ghost w-full' : 'btn w-full'}>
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
            <button type="button" className="btn btn-ghost w-full" onClick={discard}>
              Discard this upload
            </button>
          </section>
        )}

        {screen === 'done' && result && (
          <section className="space-y-6" data-testid="upload-done">
            <div>
              <p className="eyebrow" style={{ color: 'var(--color-win)' }}>
                Staged on the laptop
              </p>
              <h1 className="m-title mt-2">
                {result.opponent} &middot; <span className="num">{result.date}</span>
              </h1>
            </div>
            <p className="text-[16px] leading-relaxed">
              {result.flags > 0
                ? `${result.flags} point${result.flags === 1 ? '' : 's'} need your review on the laptop before the match counts.`
                : 'Nothing was flagged. Finalize it on the laptop to load it into your stats.'}{' '}
              Open Overview there &mdash; it&rsquo;s under &ldquo;From your phone&rdquo;.
            </p>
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
              <ul className="space-y-2 border-t border-[var(--color-line)] pt-4">
                {result.notes.map((note) => (
                  <li key={note} className="text-[13px] leading-relaxed text-[var(--color-dim)]">
                    {note}
                  </li>
                ))}
              </ul>
            )}
            <button
              type="button"
              className="btn w-full"
              onClick={() => {
                setFormError(null)
                setScreen('form')
              }}
            >
              Add another match
            </button>
          </section>
        )}
      </main>
    </div>
  )
}

