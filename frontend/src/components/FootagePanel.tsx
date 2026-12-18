import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { api, ApiError } from '../api'
import type { FootageStatus } from '../types'

/** Polled this often only while a run is going; never while idle. Each
 *  poll is cheap (the server caches everything but the run's progress). */
const RUNNING_POLL_MS = 2000

interface FootagePanelProps {
  jsonFilename: string
  /** Called when a run finishes, so the caller can reload the points it
   *  auto-confirmed out of the queue. */
  onFinished: () => void
  /** Told whenever a run starts or stops, so the caller can hold back
   *  confirmations while the run is writing verdicts. */
  onRunningChange?: (running: boolean) => void
}

/**
 * Checking a staged match's flagged points against its own footage.
 *
 * Deliberately never automatic: a run costs real money, so the estimate is
 * shown first and nothing starts until it's clicked. When footage can't be
 * used — most often SwingVision's condensed export, whose timestamps point
 * at the full recording — this says so plainly instead of offering a button
 * that would check the wrong rallies. A rallies-only video can still be
 * checked rally by rally, but only when the reviewer picks that path by
 * name: each rally is found by its shots first, never by the sheet's times.
 */
export default function FootagePanel({
  jsonFilename,
  onFinished,
  onRunningChange,
}: FootagePanelProps) {
  const [status, setStatus] = useState<FootageStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const finishedRef = useRef(false)

  async function load() {
    try {
      setStatus(await api.footageStatus(jsonFilename))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to read footage status.')
    }
  }

  useEffect(() => {
    load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jsonFilename])

  // Poll only while a run is actually going, and tell the caller once, so a
  // finished run doesn't keep refetching the whole review queue.
  const running = status?.job?.state === 'running'
  useEffect(() => {
    onRunningChange?.(running)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running])
  useEffect(() => {
    if (!running) {
      if (status?.job?.state === 'done' && !finishedRef.current) {
        finishedRef.current = true
        onFinished()
      }
      return
    }
    const id = window.setInterval(load, RUNNING_POLL_MS)
    return () => window.clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, status?.job?.state])

  async function start(source?: 'condensed_rallies') {
    setStarting(true)
    setError(null)
    finishedRef.current = false
    try {
      await api.startFootageCheck(jsonFilename, source)
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to start the footage check.')
    } finally {
      setStarting(false)
    }
  }

  if (!status) {
    // A failed first read is said (with a retry), not hidden: the panel
    // vanishing looked like "no footage check for this match".
    return error ? (
      <div className="panel-sunk mt-5 flex flex-wrap items-center gap-4 p-5 text-[14px]" role="alert">
        <span className="text-[var(--color-dim)]">{error}</span>
        <button
          type="button"
          className="btn"
          data-testid="footage-status-retry"
          onClick={() => {
            setError(null)
            void load()
          }}
        >
          Try again
        </button>
      </div>
    ) : null
  }

  const job = status.job
  const progress = job?.progress
  const summary = job?.summary
  const total = status.eligible_points - status.already_checked
  // What the run costs on the backend it will actually use: nothing billed
  // on the subscription (the API price only as a labelled reference).
  const subscription = status.backend === 'claude-code'
  const timeOf = (m: number | null) =>
    m === null ? '' : m >= 90 ? `~${Math.round(m / 60)} h` : `~${m} min`
  const priceOf = (usd: number | null, listPrice: number | null) =>
    subscription
      ? `no API charge${listPrice != null ? ` (API list price ~$${listPrice.toFixed(2)}, reference only)` : ''}`
      : `~$${usd?.toFixed(2)}`
  const time = timeOf(status.estimate_minutes ?? null)
  const price = priceOf(status.estimate_usd, status.list_price_usd)
  const condensed = status.condensed ?? null
  // The uploader's rally count caps what any check can reach, so it sits
  // with the denominator wherever the denominator is shown.
  const coverage = (played: number, rallies: number | null) => (
    <p className="num text-[12px] text-[var(--color-dim)]" data-testid="footage-coverage">
      Of {played} points played
      {rallies != null && <> &middot; {rallies} rallies in the footage (your count)</>}
    </p>
  )

  return (
    <div className="panel-sunk mt-5 p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <span className="eyebrow">Check against footage</span>
        {status.available && !job && (
          <span className="eyebrow num" data-testid="footage-estimate">
            {total} points &middot; {subscription ? 'subscription' : `~$${status.estimate_usd?.toFixed(2)}`}
            {time && <> &middot; {time}</>}
          </span>
        )}
      </div>

      {!summary && status.points_played > 0 && (
        <div className="mt-3">{coverage(status.points_played, status.footage_rally_count)}</div>
      )}

      {/* Why it can't run, when it can't. */}
      {!status.available && !job && (
        <p className="mt-3 text-[13px] leading-relaxed text-[var(--color-dim)]">
          {status.reason ?? 'Footage checking is unavailable for this match.'}
        </p>
      )}

      {status.available && !job && (
        <>
          <p className="mt-3 text-[13px] leading-relaxed text-[var(--color-dim)]">
            Claude watches the video around each flagged point and judges it without being
            told what the tracker recorded. Points where both agree are confirmed for you;
            anything it can&rsquo;t settle still comes to you, with its reading attached.
          </p>
          <p className="num mt-2 text-[12px] text-[var(--color-dim)]">
            {subscription ? 'Through your Claude Code subscription' : 'Through the Anthropic API'}
            : {price}
            {time && `, ${time}`}.
          </p>
          <button className="btn btn-sm mt-4" onClick={() => start()} disabled={starting}>
            {starting ? 'Starting…' : `Check ${total} points`}
          </button>
        </>
      )}

      {/* A rallies-only video: refused above for the full check, offered
          here as its own explicit choice, with its own estimate first. */}
      {!status.available && !job && condensed && (
        <div
          className="mt-4 border-t border-[var(--color-line)] pt-4"
          data-testid="footage-condensed"
        >
          <p className="eyebrow">Check the rallies-only video instead</p>
          <p className="mt-2 text-[13px] leading-relaxed text-[var(--color-dim)]">
            This video is shorter than the times the sheet records, which is usually
            SwingVision&rsquo;s rallies-only cut. It can still be checked rally by rally: Claude
            first looks for each point&rsquo;s rally by its shots, then judges only the rallies
            it finds. Points whose rally is not found in this video stay flagged for you, marked
            &ldquo;not in this footage&rdquo;.
          </p>
          <p
            className="num mt-2 text-[12px] text-[var(--color-dim)]"
            data-testid="footage-condensed-estimate"
          >
            {total} points &middot;{' '}
            {subscription ? 'through your Claude Code subscription' : 'through the Anthropic API'}
            : {priceOf(condensed.estimate_usd, condensed.list_price_usd)}
            {timeOf(condensed.estimate_minutes) && `, ${timeOf(condensed.estimate_minutes)}`}.
          </p>
          {condensed.available && (
            <button
              className="btn btn-sm mt-4"
              data-testid="footage-start-condensed"
              onClick={() => start('condensed_rallies')}
              disabled={starting}
            >
              {starting ? 'Starting…' : `Check ${total} points in the rallies-only video`}
            </button>
          )}
        </div>
      )}

      <AnimatePresence>
        {running && progress && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4">
            <div className="h-px w-full bg-[var(--color-line-strong)]">
              <motion.div
                className="h-px bg-[var(--color-accent)]"
                animate={{ width: `${total ? (progress.checked / total) * 100 : 0}%` }}
                transition={{ type: 'spring', stiffness: 120, damping: 24 }}
              />
            </div>
            <p className="num mt-3 text-[12px] text-[var(--color-dim)]">
              {progress.checked} / {total} checked &middot; {progress.agreed} confirmed
              {progress.not_in_footage > 0 && (
                <>
                  {' '}
                  &middot; {progress.not_in_footage} not in this footage
                </>
              )}{' '}
              {!subscription && <>&middot; ${progress.usd.toFixed(2)} so far</>}
            </p>
          </motion.div>
        )}
      </AnimatePresence>

      {running && !progress && (
        <p className="mt-4 text-[13px] text-[var(--color-dim)]">Pulling frames…</p>
      )}

      {summary && (
        <div className="mt-4 border-t border-[var(--color-line)] pt-4">
          {/* The denominator always goes first. "Confirmed" alone invites
              reading it as coverage; "confirmed, of N points played" makes
              the missing ones visible instead of invisible. */}
          <div className="mb-2">
            {coverage(summary.points_played, summary.footage_rally_count)}
          </div>
          <p className="text-[14px]">
            <span className="num" style={{ color: 'var(--color-win)' }}>
              {summary.agreed}
            </span>{' '}
            confirmed by footage &middot;{' '}
            <span className="num">{summary.disagreed}</span> disagreed &middot;{' '}
            <span className="num">{summary.inconclusive}</span> unclear
            {summary.not_in_footage > 0 && (
              <>
                {' '}
                &middot; <span className="num">{summary.not_in_footage}</span> not in this
                footage
              </>
            )}
            {summary.failed > 0 && (
              <>
                {' '}
                &middot; <span className="num">{summary.failed}</span> failed
              </>
            )}
          </p>
          <p className="num mt-2 text-[12px] text-[var(--color-dim)]">
            {subscription ? 'Billed $0.00 (subscription)' : `Cost $${summary.usd.toFixed(2)}`}
          </p>
          {summary.not_in_footage > 0 && (
            <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
              SwingVision&rsquo;s rallies-only export does not contain every point
              in the sheet. Those stay flagged for you to settle - we can&rsquo;t
              verify what isn&rsquo;t in the file.
            </p>
          )}
          {summary.notes.map((note) => (
            <p key={note} className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>
              {note}
            </p>
          ))}
        </div>
      )}

      {job?.state === 'failed' && (
        <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>
          {job.error}
        </p>
      )}

      {error && (
        <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>
          {error}
        </p>
      )}
    </div>
  )
}
