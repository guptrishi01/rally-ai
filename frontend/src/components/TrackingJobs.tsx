import { useCallback, useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { api, ApiError } from '../api'
import type { TrackingJob } from '../types'
import { TRACK_DETECTORS, TRACK_TIME_CAVEAT } from '../trackDetectors'

interface TrackingJobsProps {
  /** Bumped by the parent after it starts a job, to fetch at once. */
  refreshKey: number
  /** Opens the review modal on a staged match. */
  onReview: (jsonFilename: string) => void
  /** Called when a job is first seen staged, so the staged list refreshes. */
  onStaged: () => void
}

const POLL_MS = 5000
// With nothing running, a slower look: a video sent from the phone appears
// here as "ready to track" without reloading the page.
const IDLE_POLL_MS = 15000

const STAGES: Record<string, string> = {
  opening: 'Reading the frame timestamps',
  calibrating: 'Calibrating the court',
  tracking: 'Tracking',
  assembling: 'Assembling points',
  staged: 'Staged',
  skipped: 'Already staged',
}

/** h:mm:ss, or "unknown" before the tracker has timed a chunk. */
function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return 'unknown'
  const whole = Math.max(0, Math.round(seconds))
  const h = Math.floor(whole / 3600)
  const m = Math.floor((whole % 3600) / 60)
  const s = whole % 60
  return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

/** A staged job whose match has been finalized: nothing left to review. */
function isLoaded(job: TrackingJob): boolean {
  return (
    (job.state === 'staged' || job.state === 'staged_elsewhere') &&
    job.loaded_match_id !== null &&
    job.loaded_match_id !== undefined
  )
}

function stateLabel(job: TrackingJob): { text: string; color: string } {
  if (isLoaded(job)) return { text: 'Loaded', color: 'var(--color-dim)' }
  switch (job.state) {
    case 'ready':
      return { text: 'Ready to track', color: 'var(--color-accent-deep)' }
    case 'running':
      return { text: 'Tracking', color: 'var(--color-accent-deep)' }
    case 'staged':
    case 'staged_elsewhere':
      return { text: 'Ready to review', color: 'var(--color-win)' }
    case 'failed':
      return { text: 'Stopped with an error', color: 'var(--color-loss)' }
    default:
      return { text: 'Interrupted', color: 'var(--color-loss)' }
  }
}

/**
 * Video-tracking jobs: each one is its own OS process, hours long, so this
 * only reads how far it has got. A stopped job is never restarted on its
 * own - the person presses Resume, and finished chunks are kept. A job the
 * tracker itself says another run cannot help (`resume_advice`) gets the
 * reason and what to do instead, and no Resume.
 */
export default function TrackingJobs({ refreshKey, onReview, onStaged }: TrackingJobsProps) {
  const [jobs, setJobs] = useState<TrackingJob[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  // The detector picked for each "ready to track" job, by staged filename.
  const [detectors, setDetectors] = useState<Record<string, string>>({})
  const seenStaged = useRef<Set<string>>(new Set())

  const load = useCallback(
    () =>
      api
        .trackingJobs()
        .then((fresh) => {
          setJobs(fresh)
          let newlyStaged = false
          for (const job of fresh) {
            if (job.state === 'staged' && !seenStaged.current.has(job.json_filename)) {
              seenStaged.current.add(job.json_filename)
              newlyStaged = true
            }
          }
          if (newlyStaged) onStaged()
        })
        .catch(() => {
          // A failed poll is not worth interrupting anyone for; the next one
          // will try again.
        }),
    [onStaged],
  )

  useEffect(() => {
    load()
  }, [load, refreshKey])

  const anyRunning = jobs.some((job) => job.state === 'running')
  useEffect(() => {
    const timer = window.setInterval(load, anyRunning ? POLL_MS : IDLE_POLL_MS)
    return () => window.clearInterval(timer)
  }, [anyRunning, load])

  async function act(job: TrackingJob, action: 'start' | 'resume' | 'dismiss') {
    setBusy(job.json_filename)
    setError(null)
    try {
      if (action === 'start') {
        await api.startReadyTracking(job.json_filename, detectors[job.json_filename] ?? 'default')
      } else if (action === 'resume') await api.resumeTracking(job.json_filename)
      else await api.dismissTracking(job.json_filename)
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'That did not work - try again.')
    } finally {
      setBusy(null)
    }
  }

  if (jobs.length === 0) return null

  return (
    <section data-testid="tracking-jobs">
      <div className="border-t border-[var(--color-line)] pt-6">
        <div className="flex items-baseline justify-between gap-6">
          <h2 className="h2 max-w-[20ch]">Tracking from video</h2>
          <span className="eyebrow num shrink-0">Long-running</span>
        </div>
        <p className="lede mt-4 text-[15px]">
          Each video is tracked in its own process &mdash; hours for a full match. You can
          close this tab or the browser and it keeps going. If the server or the computer
          restarts, come back and press Resume: finished chunks are kept. A video sent from
          the phone without an export waits here until you press Start.
        </p>
      </div>

      {error && (
        <p className="mt-4 text-[14px]" style={{ color: 'var(--color-loss)' }}>
          {error}
        </p>
      )}

      <div className="mt-6 space-y-4">
        {jobs.map((job) => {
          const label = stateLabel(job)
          const p = job.progress
          const share = p && p.chunks_total > 0 ? p.chunks_done / p.chunks_total : 0
          return (
            <div
              key={job.json_filename}
              className="panel-sunk p-5"
              data-testid="tracking-job"
            >
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <div className="min-w-0">
                  <p className="h3 break-words">{job.opponent}</p>
                  <p className="num mt-1 break-all text-[12px] text-[var(--color-dim)]">
                    {job.date} &middot; {job.video}
                    {job.prepared_by === 'phone' && ' · sent from the phone'}
                    {job.launches > 1 && ` · launch ${job.launches}`}
                  </p>
                </div>
                <span className="eyebrow" style={{ color: label.color }}>
                  {label.text}
                </span>
              </div>

              {job.state === 'ready' && (
                <fieldset className="mt-4" data-testid="ready-to-track">
                  <legend className="text-[13px]">
                    The video is on this computer. Choose a ball detector and start tracking
                    when you can leave the computer to it &mdash; one match is tracked at a time.
                  </legend>
                  <div className="mt-3 space-y-2">
                    {TRACK_DETECTORS.map((option) => (
                      <label key={option.value} className="flex items-start gap-2 text-[13px]">
                        <input
                          type="radio"
                          name={`ball_detector_${job.json_filename}`}
                          value={option.value}
                          className="mt-1"
                          checked={(detectors[job.json_filename] ?? 'default') === option.value}
                          onChange={() =>
                            setDetectors((d) => ({ ...d, [job.json_filename]: option.value }))
                          }
                        />
                        <span>
                          <span className="font-medium">{option.label}</span>{' '}
                          <span className="num">({option.estimate})</span>
                          <span className="block text-[12px] text-[var(--color-dim)]">
                            {option.tradeoff}
                          </span>
                        </span>
                      </label>
                    ))}
                  </div>
                  <p className="mt-2 text-[12px] text-[var(--color-dim)]">{TRACK_TIME_CAVEAT}</p>
                </fieldset>
              )}

              {isLoaded(job) && (
                <p className="mt-4 text-[13px] text-[var(--color-dim)]" data-testid="tracking-loaded">
                  Reviewed and loaded as match <span className="num">#{job.loaded_match_id}</span>{' '}
                  &mdash; it is in Statistics, the Journal and Film Review. Nothing is left to
                  review here.
                </p>
              )}

              {p && job.state !== 'staged' && job.state !== 'ready' && (
                <div className="mt-4">
                  <div className="flex flex-wrap items-baseline justify-between gap-2 text-[13px]">
                    <span>{STAGES[p.stage] ?? p.stage}</span>
                    {p.chunks_total > 0 && (
                      <span className="num text-[var(--color-dim)]">
                        chunk {p.chunks_done} of {p.chunks_total}
                        {p.chunks_resumed > 0 && ` (${p.chunks_resumed} from checkpoints)`}
                      </span>
                    )}
                  </div>
                  <div className="mt-2 h-1 overflow-hidden rounded-full bg-[var(--color-line)]">
                    <motion.div
                      className="h-1 rounded-full bg-[var(--color-accent)]"
                      animate={{ width: `${share * 100}%` }}
                      transition={{ type: 'spring', stiffness: 120, damping: 24 }}
                    />
                  </div>
                  <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 text-[12px] sm:grid-cols-3">
                    <div>
                      <dt className="eyebrow">Video done</dt>
                      <dd className="num mt-1">
                        {(p.video_seconds_done / 60).toFixed(1)} of{' '}
                        {(p.video_seconds / 60).toFixed(1)} min
                      </dd>
                    </div>
                    <div>
                      <dt className="eyebrow">Tracking left</dt>
                      <dd className="num mt-1">{clock(p.eta_seconds)}</dd>
                      <dd className="mt-1 text-[11px] text-[var(--color-dim)]">
                        then assembling the points, up to ~15 min more
                      </dd>
                    </div>
                    <div>
                      <dt className="eyebrow">Speed</dt>
                      <dd className="num mt-1">
                        {p.seconds_per_video_minute === null
                          ? 'timed after the first chunk'
                          : `${Math.round(p.seconds_per_video_minute)}s per video minute`}
                      </dd>
                    </div>
                  </dl>
                  {p.message && (
                    <p className="mt-3 text-[12px] leading-relaxed text-[var(--color-dim)]">
                      {p.message}
                    </p>
                  )}
                </div>
              )}

              {!p && job.state === 'running' && (
                <p className="mt-4 text-[13px] text-[var(--color-dim)]">
                  Starting up &mdash; progress appears once the tracker has opened the video.
                </p>
              )}

              {job.error && (
                <p className="mt-3 break-words text-[13px]" style={{ color: 'var(--color-loss)' }}>
                  {job.error}
                </p>
              )}
              {job.state === 'staged_elsewhere' && (
                <p className="mt-3 text-[13px] text-[var(--color-dim)]">
                  Finished, and staged as <span className="num">{job.staged_as}</span> rather than
                  under this job&rsquo;s own name. Review it from there; there is nothing to resume.
                </p>
              )}
              {job.resume_advice && (
                <p className="mt-3 break-words text-[13px]" data-testid="tracking-no-resume">
                  {job.resume_advice} There is no Resume here because it would run the same
                  way and stop at the same place. Dismiss this job when you have read it.
                </p>
              )}
              {job.state === 'interrupted' && job.resumable && (
                <p className="mt-3 text-[13px] text-[var(--color-dim)]">
                  The tracking process is no longer running and did not finish. Resume carries
                  on from the last finished chunk.
                </p>
              )}

              <div className="mt-4 flex flex-wrap gap-3">
                {job.state === 'ready' && (
                  <button
                    className="btn btn-sm"
                    data-testid="start-ready-tracking"
                    disabled={busy === job.json_filename}
                    onClick={() => act(job, 'start')}
                  >
                    Start tracking
                  </button>
                )}
                {job.state === 'staged' && !isLoaded(job) && (
                  <button className="btn btn-sm" onClick={() => onReview(job.json_filename)}>
                    Review the points
                  </button>
                )}
                {job.state === 'staged_elsewhere' && job.staged_as && !isLoaded(job) && (
                  <button className="btn btn-sm" onClick={() => onReview(job.staged_as!)}>
                    Review the points
                  </button>
                )}
                {job.state === 'staged' && (
                  <a className="btn btn-sm btn-ghost" href={`#/match-review/${encodeURIComponent(job.json_filename)}`}>
                    Footage review (experimental)
                  </a>
                )}
                {job.resumable && (
                  <button
                    className="btn btn-sm"
                    disabled={busy === job.json_filename}
                    onClick={() => act(job, 'resume')}
                  >
                    Resume tracking
                  </button>
                )}
                {job.state !== 'running' && (
                  <button
                    className="btn btn-ghost btn-sm"
                    disabled={busy === job.json_filename}
                    onClick={() => act(job, 'dismiss')}
                  >
                    Dismiss
                  </button>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
