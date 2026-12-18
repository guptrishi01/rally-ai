import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../api'
import { companionApi } from '../companion/laptopApi'
import {
  formatBytes,
  shortSha,
  spacedCode,
  type CompanionInbox,
  type InboxSubmission,
  type PairingCode,
} from '../companion/types'

interface PhoneCompanionProps {
  /** Opens the review modal on a staged match. */
  onReview: (jsonFilename: string) => void
  /** Called when a submission is first seen staged, so the staged list refreshes. */
  onStaged: () => void
}

const BUSY_POLL_MS = 3000
const IDLE_POLL_MS = 15000
/** Minutes without a byte from the phone before the inbox says it has gone quiet. */
const QUIET_MINUTES = 2

function mmss(seconds: number): string {
  const whole = Math.max(0, Math.ceil(seconds))
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** A date with hours and minutes, so two pairings on one day can be told apart. */
function pairedTime(iso: string): string {
  const parsed = new Date(iso)
  return Number.isNaN(parsed.getTime())
    ? iso
    : parsed.toLocaleString(undefined, {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
        hour: 'numeric',
        minute: '2-digit',
      })
}

function stateLabel(item: InboxSubmission): { text: string; color: string } {
  if (item.state === 'staged' && item.metadata.kind === 'practice') {
    // Kept as a practice session for Wall practice below; nothing was tracked.
    return { text: 'Kept as practice', color: 'var(--color-win)' }
  }
  if (item.state === 'staged' && item.track_video) {
    return { text: 'Sent to tracking', color: 'var(--color-win)' }
  }
  if (item.state === 'staged') return { text: 'Staged', color: 'var(--color-win)' }
  if (item.state === 'failed') return { text: 'Could not stage', color: 'var(--color-loss)' }
  if (item.ready) return { text: 'Ready to process', color: 'var(--color-accent-deep)' }
  if (item.state === 'uploading') return { text: 'Uploading', color: 'var(--color-accent-deep)' }
  return { text: 'Awaiting files', color: 'var(--color-dim)' }
}

/** The QR code, drawn from the server's module path at one unit per module. */
function QrCode({ size, path, label }: { size: number; path: string; label: string }) {
  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      role="img"
      aria-label={label}
      data-testid="pairing-qr"
      className="block h-auto w-full"
      shapeRendering="crispEdges"
    >
      {/* Always black on white whatever the theme: scanners expect it. */}
      <rect width={size} height={size} fill="#ffffff" />
      <path d={path} fill="#000000" />
    </svg>
  )
}

/**
 * "Add a match from your phone": pairs a phone by QR code and lists what it
 * has sent. The phone does the uploading; this only shows progress and lets
 * the person at the laptop stage, review, drop, or unpair.
 */
export default function PhoneCompanion({ onReview, onStaged }: PhoneCompanionProps) {
  const [inbox, setInbox] = useState<CompanionInbox | null>(null)
  const [pairing, setPairing] = useState<PairingCode | null>(null)
  const [linkIndex, setLinkIndex] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  // When the inbox was last read: how long an upload has gone quiet is
  // measured against this, not against a clock read while rendering.
  const [loadedAt, setLoadedAt] = useState(() => Date.now())
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const seenStaged = useRef<Set<string> | null>(null)
  // Held in a ref: the parent passes a fresh function every render, and
  // polling must not restart (and refetch) each time it does.
  const onStagedRef = useRef(onStaged)
  useEffect(() => {
    onStagedRef.current = onStaged
  }, [onStaged])

  const load = useCallback(
    () =>
      companionApi
        .inbox()
        .then((fresh) => {
          setInbox(fresh)
          setLoadedAt(Date.now())
          const staged = fresh.submissions
            .filter((s) => s.state === 'staged')
            .map((s) => s.submission_id)
          // The first load only learns what was already staged; a submission
          // that becomes staged afterwards is news the staged list should hear.
          if (seenStaged.current === null) {
            seenStaged.current = new Set(staged)
          } else if (staged.some((id) => !seenStaged.current!.has(id))) {
            staged.forEach((id) => seenStaged.current!.add(id))
            onStagedRef.current()
          }
        })
        .catch(() => {
          // A failed poll is not worth interrupting anyone for; the next one tries again.
        }),
    [],
  )

  useEffect(() => {
    load()
  }, [load])

  const expiresAt = pairing ? new Date(pairing.expires_at).getTime() : 0
  const secondsLeft = pairing ? (expiresAt - now) / 1000 : 0
  const codeLive = Boolean(pairing) && secondsLeft > 0
  const inFlight = Boolean(
    inbox?.submissions.some((s) => s.state === 'uploading' || s.state === 'awaiting_files'),
  )

  useEffect(() => {
    const timer = window.setInterval(load, codeLive || inFlight ? BUSY_POLL_MS : IDLE_POLL_MS)
    return () => window.clearInterval(timer)
  }, [codeLive, inFlight, load])

  useEffect(() => {
    if (!pairing) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [pairing])

  async function newCode() {
    setError(null)
    setBusy('code')
    try {
      setPairing(await companionApi.newCode())
      setLinkIndex(0)
      setNow(Date.now())
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not make a pairing code.')
    } finally {
      setBusy(null)
    }
  }

  async function act(key: string, run: () => Promise<unknown>) {
    setBusy(key)
    setError(null)
    try {
      await run()
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'That did not work - try again.')
      await load()
    } finally {
      setBusy(null)
    }
  }

  const link = pairing?.links[linkIndex] ?? null
  const lanOff = inbox ? !inbox.lan_enabled : false

  return (
    <section data-testid="phone-companion">
      <div className="border-t border-[var(--color-line)] pt-6">
        <div className="flex items-baseline justify-between gap-6">
          <h2 className="h2 max-w-[20ch]">Add a match from your phone</h2>
          <span className="eyebrow num shrink-0">Phone companion</span>
        </div>
        <p className="lede mt-4 text-[15px]">
          Scan the code with your phone&rsquo;s camera, fill in the match on the phone, and
          send the export and video straight from it. Both devices need to be on the same
          Wi-Fi. Nothing reaches your stats until you review it here.
        </p>
      </div>

      {lanOff && (
        <div
          className="panel-sunk mt-6 p-5 text-[14px] leading-relaxed"
          data-testid="companion-lan-off"
          role="status"
        >
          <p>
            <strong className="font-medium">Your phone can&rsquo;t reach this computer yet.</strong>{' '}
            Rally AI only listens to this computer unless it is started with{' '}
            <code className="num text-[13px]">--lan</code>. Stop the server and run:
          </p>
          <pre className="num mt-3 overflow-x-auto rounded-md bg-[var(--color-paper)] px-3 py-2 text-[13px]">
            python webapp/app.py --lan
          </pre>
        </div>
      )}

      <div className="mt-8 grid gap-8 md:grid-cols-[minmax(0,1fr)_minmax(0,300px)]">
        <div>
          {pairing ? (
            <div>
              <p className="eyebrow">Pairing code</p>
              <p className="num mt-2 text-[34px] tracking-[0.06em]" data-testid="pairing-code">
                {spacedCode(pairing.code)}
              </p>
              <p className="num mt-1 text-[12px] text-[var(--color-faint)]" aria-live="polite">
                {codeLive
                  ? `Single use · expires in ${mmss(secondsLeft)}`
                  : 'Expired · make a new one to pair'}
              </p>
              {link && codeLive && (
                <p className="mt-4 break-all text-[12px] text-[var(--color-dim)]">
                  No camera? Open <span className="num">{link.url.split('#')[0]}</span> on the
                  phone and type the code.
                </p>
              )}
              {pairing.links.length > 1 && codeLive && (
                <div className="mt-4">
                  <p className="text-[12px] text-[var(--color-dim)]">
                    This computer has more than one network address. If the phone can&rsquo;t
                    open it, try the next address:
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {pairing.links.map((item, index) => (
                      <button
                        key={item.address}
                        type="button"
                        className="btn btn-ghost btn-sm num"
                        aria-pressed={index === linkIndex}
                        onClick={() => setLinkIndex(index)}
                        style={
                          index === linkIndex ? { borderColor: 'var(--color-accent)' } : undefined
                        }
                      >
                        {item.address}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {codeLive && (
                <p className="mt-4 text-[12px] text-[var(--color-dim)]" data-testid="connect-help">
                  Still can&rsquo;t connect? Set this Wi-Fi to Private in Windows, allow Python
                  through the firewall on Private networks, and keep the phone on the same Wi-Fi
                  (guest networks often block devices from reaching each other).
                </p>
              )}
              <button
                type="button"
                className="btn btn-ghost btn-sm mt-5"
                onClick={newCode}
                disabled={busy === 'code'}
              >
                {codeLive ? 'New code' : 'Make a new code'}
              </button>
            </div>
          ) : (
            <div>
              <button
                type="button"
                className="btn"
                data-testid="show-pairing-code"
                onClick={newCode}
                disabled={busy === 'code'}
              >
                Pair a phone
                <span aria-hidden>&#8594;</span>
              </button>
              <p className="mt-3 text-[13px] text-[var(--color-dim)]">
                Shows a QR code and a single-use code, valid for five minutes.
              </p>
            </div>
          )}

          <div className="mt-6 text-[12px] leading-relaxed text-[var(--color-dim)]">
            <p>
              <strong className="font-medium text-[var(--color-ink)]">Who else is on this Wi-Fi?</strong>{' '}
              With <span className="num">--lan</span> on, every device on the network can reach
              this computer&rsquo;s address. They can&rsquo;t see your matches without pairing,
              but a code on screen is a key for five minutes, so don&rsquo;t show it where others
              can read it. Use your home network, not caf&eacute;, campus or office Wi-Fi, and
              stop the server or restart it without <span className="num">--lan</span> when
              you&rsquo;re done.
            </p>
          </div>
        </div>

        <div>
          {pairing && codeLive && link ? (
            <div className="panel p-4">
              <QrCode
                size={link.qr.size}
                path={link.qr.path}
                label={`QR code to pair a phone, opening ${link.url.split('#')[0]}`}
              />
            </div>
          ) : pairing && codeLive ? (
            <div className="panel-sunk p-5 text-[13px] leading-relaxed" role="status">
              Couldn&rsquo;t find this computer&rsquo;s Wi-Fi address, so there is no QR code.
              Check it is connected to Wi-Fi, then make a new code.
            </div>
          ) : null}
        </div>
      </div>

      {error && (
        <p className="mt-6 text-[14px]" style={{ color: 'var(--color-loss)' }} role="alert">
          {error}
        </p>
      )}

      <div className="panel-sunk mt-8 p-5" data-testid="companion-inbox">
        <p className="eyebrow">From your phone</p>
        {!inbox || inbox.submissions.length === 0 ? (
          <p className="mt-3 text-[15px] text-[var(--color-faint)]">Nothing waiting yet</p>
        ) : (
          <ul className="mt-2">
            {inbox.submissions.map((item) => {
              const label = stateLabel(item)
              const pct =
                item.bytes_total > 0 ? Math.round((item.bytes_received / item.bytes_total) * 100) : 0
              // A wall-practice upload is never a match: no opponent, no result.
              const practice = item.metadata.kind === 'practice'
              const opponent = practice ? 'Wall practice' : String(item.metadata.opponent ?? 'Match')
              const result = practice ? 'practice' : item.metadata.result === 'W' ? 'Won' : 'Lost'
              return (
                <li
                  key={item.submission_id}
                  className="border-t border-[var(--color-line)] py-4 first:border-t-0"
                  data-testid={`inbox-${item.submission_id}`}
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                    <p className="min-w-0 break-words">
                      <span className="h3">{opponent}</span>{' '}
                      <span className="num ml-1 text-[12px] text-[var(--color-dim)]">
                        {String(item.metadata.date ?? '')} &middot; {result}
                      </span>
                    </p>
                    <span className="eyebrow num" style={{ color: label.color }}>
                      {label.text}
                    </span>
                  </div>
                  {item.state !== 'staged' && item.bytes_total > 0 && (
                    <div className="mt-3">
                      <div
                        className="h-[6px] w-full overflow-hidden rounded-full bg-[var(--color-paper-sink)]"
                        role="progressbar"
                        aria-valuenow={pct}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-label={`Upload of ${opponent}`}
                      >
                        <div
                          className="h-full rounded-full bg-[var(--color-accent)] transition-[width] duration-500"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <p className="num mt-1 text-[11px] text-[var(--color-dim)]">
                        {formatBytes(item.bytes_received)} of {formatBytes(item.bytes_total)}{' '}
                        &middot; {item.files.length} file{item.files.length === 1 ? '' : 's'}
                      </p>
                      {(() => {
                        // A locked phone or one off the Wi-Fi sends nothing,
                        // and a bar that just stops reads as the laptop
                        // being stuck. Say so after a couple of minutes.
                        const quietMin = Math.floor(
                          (loadedAt - Date.parse(item.updated_at)) / 60000,
                        )
                        if (
                          item.bytes_received >= item.bytes_total ||
                          !Number.isFinite(quietMin) ||
                          quietMin < QUIET_MINUTES
                        ) {
                          return null
                        }
                        return (
                          <p
                            className="mt-1 text-[12px] leading-relaxed"
                            style={{ color: 'var(--color-accent)' }}
                            data-testid={`inbox-quiet-${item.submission_id}`}
                          >
                            Nothing new from the phone for {quietMin} min &mdash; it may be locked
                            or off the Wi-Fi. Open the page on the phone again and it carries on
                            from here.
                          </p>
                        )
                      })()}
                    </div>
                  )}
                  {item.files.length > 0 && (
                    <ul className="mt-2 space-y-1" data-testid={`inbox-files-${item.submission_id}`}>
                      {item.files.map((file) => (
                        <li
                          key={file.slot}
                          className="flex flex-wrap justify-between gap-x-3 text-[12px]"
                        >
                          <span className="min-w-0 break-all">{file.slot}</span>
                          <span
                            className="num shrink-0"
                            style={{
                              color: file.verified
                                ? 'var(--color-win)'
                                : file.verify_error
                                  ? 'var(--color-loss)'
                                  : 'var(--color-dim)',
                            }}
                          >
                            {file.verified
                              ? `verified ${shortSha(file.server_sha256)} · ${file.total_bytes.toLocaleString()} bytes`
                              : file.verify_error
                                ? 'did not verify'
                                : !file.complete
                                  ? 'not all bytes yet'
                                  : file.client_sha256
                                    ? 'checked when staged'
                                    : 'no checksum from the phone'}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {item.state === 'awaiting_files' && (
                    <p className="mt-2 text-[12px] text-[var(--color-dim)]">
                      Details arrived; the files haven&rsquo;t started yet.
                    </p>
                  )}
                  {(item.upload_notes ?? []).length > 0 && (
                    <ul
                      className="mt-3 space-y-1 border-l-2 border-[var(--color-accent)] pl-3 text-[13px] leading-relaxed"
                      data-testid={`inbox-notes-${item.submission_id}`}
                      aria-label="Notes about this upload"
                    >
                      {(item.upload_notes ?? []).map((note, index) => (
                        <li key={index} className="break-words">
                          {note}
                        </li>
                      ))}
                    </ul>
                  )}
                  {item.error && (
                    <p className="mt-2 text-[12px]" style={{ color: 'var(--color-loss)' }}>
                      {item.error}
                    </p>
                  )}
                  <div className="mt-3 flex flex-wrap gap-2">
                    {/* A video sent for tracking has nothing to review until the
                        tracker stages it; it is under "Tracking from video". */}
                    {item.state === 'staged' && item.json_filename && !item.track_video && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        data-testid={`inbox-review-${item.submission_id}`}
                        onClick={() => onReview(item.json_filename!)}
                      >
                        Review
                      </button>
                    )}
                    {item.ready && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={busy === item.submission_id}
                        onClick={() =>
                          act(item.submission_id, () => companionApi.stage(item.submission_id))
                        }
                      >
                        {busy === item.submission_id
                          ? 'Staging…'
                          : item.state === 'failed'
                            ? 'Try staging again'
                            : practice
                              ? 'Keep as practice'
                              : item.track_video
                              ? 'Send to tracking'
                              : 'Stage now'}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      disabled={busy === item.submission_id}
                      onClick={() => {
                        const prompt =
                          item.state === 'staged'
                            ? 'Remove this from the list? The staged match stays.'
                            : 'Drop this submission and everything uploaded for it?'
                        if (window.confirm(prompt)) {
                          act(item.submission_id, () => companionApi.drop(item.submission_id))
                        }
                      }}
                    >
                      {item.state === 'staged' ? 'Clear' : 'Drop'}
                    </button>
                  </div>
                </li>
              )
            })}
          </ul>
        )}
      </div>

      {inbox && inbox.devices.length > 0 && (
        <div className="mt-6" data-testid="paired-devices">
          <p className="eyebrow">Paired phones</p>
          <ul className="mt-2">
            {inbox.devices.map((device) => (
              <li
                key={device.id}
                className="flex flex-wrap items-baseline justify-between gap-3 border-t border-[var(--color-line)] py-3"
              >
                <span className="text-[14px]">
                  {device.name}{' '}
                  <span className="num ml-1 text-[12px] text-[var(--color-dim)]">
                    paired {pairedTime(device.paired_at)}
                  </span>
                </span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={busy === device.id}
                  onClick={() => {
                    if (window.confirm(`Unpair ${device.name}? It will need a new code to send matches.`)) {
                      act(device.id, () => companionApi.revoke(device.id))
                    }
                  }}
                >
                  Unpair
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
