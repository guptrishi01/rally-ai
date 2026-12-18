import { useCallback, useEffect, useState } from 'react'
import { ApiError } from '../api'
import { formatBytes } from '../companion/types'
import {
  practiceApi,
  type PracticeJob,
  type PracticeSession,
  type PracticeSummary,
  type RenderChoice,
} from '../practice/api'

const POLL_MS = 4000
const IDLE_POLL_MS = 15000

function jobLabel(job: PracticeJob, kind: 'track' | 'render'): { text: string; color: string } {
  switch (job.state) {
    case 'ready':
      return { text: 'Ready to track', color: 'var(--color-accent-deep)' }
    case 'running':
      return {
        text: kind === 'track' ? 'Tracking' : 'Rendering',
        color: 'var(--color-accent-deep)',
      }
    case 'done':
      return { text: kind === 'track' ? 'Tracked' : 'Rendered', color: 'var(--color-win)' }
    case 'failed':
      return { text: 'Stopped with an error', color: 'var(--color-loss)' }
    case 'interrupted':
      return { text: 'Interrupted', color: 'var(--color-loss)' }
    default:
      return { text: '', color: 'var(--color-dim)' }
  }
}

function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : `${Math.round(value * 100)}%`
}

function seconds(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : `${value.toFixed(2)} s`
}

function Progress({ job }: { job: PracticeJob }) {
  const p = job.progress
  return (
    <div className="mt-4" data-testid="practice-progress">
      <div className="flex flex-wrap items-baseline justify-between gap-2 text-[13px]">
        <span>{p ? p.stage : 'Starting up'}</span>
        <span className="num text-[var(--color-dim)]">{p ? `${p.percent}%` : ''}</span>
      </div>
      <div className="mt-2 h-1 overflow-hidden rounded-full bg-[var(--color-line)]">
        <div
          className="h-1 rounded-full bg-[var(--color-accent)] transition-[width] duration-500"
          style={{ width: `${p ? p.percent : 0}%` }}
        />
      </div>
      {p?.message && (
        <p className="mt-2 break-words text-[12px] text-[var(--color-dim)]">{p.message}</p>
      )}
    </div>
  )
}

/** The session's own numbers - this session only, never a match statistic. */
function Summary({ summary }: { summary: PracticeSummary }) {
  const tiles: [string, string][] = [
    ['Hits', String(summary.hits ?? '—')],
    ['Rallies', String(summary.rallies ?? '—')],
    ['Longest rally', `${summary.hits_per_rally.longest ?? '—'} hits`],
    ['Mean rally', `${summary.hits_per_rally.mean ?? '—'} hits`],
    ['Time between hits', seconds(summary.tempo_seconds?.median)],
    ['Hit to wall', seconds(summary.hit_to_wall_seconds?.median)],
  ]
  return (
    <div className="mt-5" data-testid="practice-summary">
      <p className="text-[13px] text-[var(--color-dim)]">
        This session&rsquo;s own numbers, as measured for this session &mdash; they never count
        towards your statistics.
        {summary.range_seconds &&
          ` Tracked ${Math.round(summary.range_seconds[0])}-${Math.round(summary.range_seconds[1])} s of the video.`}
      </p>
      <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3">
        {tiles.map(([label, value]) => (
          <div key={label}>
            <dt className="eyebrow">{label}</dt>
            <dd className="num mt-1 text-[18px]">{value}</dd>
          </div>
        ))}
      </dl>
      <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2">
        <div>
          <p className="eyebrow">Strokes</p>
          <ul className="mt-2 space-y-1 text-[13px]" data-testid="practice-strokes">
            {Object.entries(summary.strokes ?? {}).map(([name, count]) => (
              <li key={name} className="flex justify-between gap-3">
                {/* An unconfident stroke stays unknown, as the overlay shows it. */}
                <span>{name === 'unknown' ? 'stroke unknown' : name}</span>
                <span className="num">{count}</span>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <p className="eyebrow">How the hits were found</p>
          <ul className="mt-2 space-y-1 text-[13px]">
            {Object.entries(summary.hits_by_provenance ?? {}).map(([name, count]) => (
              <li key={name} className="flex justify-between gap-3">
                <span>{name}</span>
                <span className="num">{count}</span>
              </li>
            ))}
            <li className="flex justify-between gap-3">
              <span>confirmed by sound</span>
              <span className="num">{summary.hits_confirmed_by_sound ?? '—'}</span>
            </li>
          </ul>
          <p className="mt-3 text-[12px] text-[var(--color-dim)]">
            Ball seen in {percent(summary.ball_rally_coverage)} of rally frames; you were found
            in {percent(summary.player_found)} of frames looked at. Positions are in{' '}
            {summary.positions}.
          </p>
        </div>
      </div>
      {summary.not_measured.length + summary.notes.length > 0 && (
        <details className="mt-4 text-[13px]">
          <summary className="cursor-pointer">What this session could not measure</summary>
          <ul className="mt-2 space-y-1 text-[12px] leading-relaxed text-[var(--color-dim)]">
            {[...summary.not_measured, ...summary.notes].map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

/**
 * Wall-practice sessions sent from the phone. Each is tracked, and its
 * skeleton overlay rendered, in its own OS process started only from here -
 * one heavy job at a time on this computer, practice and match tracking
 * together. A practice session is never a match and never reaches the
 * statistics.
 */
export default function PracticeInbox() {
  const [sessions, setSessions] = useState<PracticeSession[]>([])
  const [busyText, setBusyText] = useState<string | null>(null)
  const [acting, setActing] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Per session: track the first N minutes (blank = whole video), hand,
  // and how much to render.
  const [minutes, setMinutes] = useState<Record<string, string>>({})
  const [hands, setHands] = useState<Record<string, 'right' | 'left'>>({})
  const [rallies, setRallies] = useState<Record<string, string>>({})

  const load = useCallback(
    () =>
      practiceApi
        .list()
        .then((fresh) => {
          setSessions(fresh.sessions)
          setBusyText(fresh.busy)
        })
        .catch(() => {
          // A failed poll tries again on the next tick.
        }),
    [],
  )

  useEffect(() => {
    load()
  }, [load])

  const anyRunning = sessions.some(
    (s) => s.track.state === 'running' || s.render.state === 'running',
  )
  useEffect(() => {
    const timer = window.setInterval(load, anyRunning ? POLL_MS : IDLE_POLL_MS)
    return () => window.clearInterval(timer)
  }, [anyRunning, load])

  async function act(id: string, call: () => Promise<unknown>) {
    setActing(id)
    setError(null)
    try {
      await call()
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'That did not work - try again.')
    } finally {
      setActing(null)
    }
  }

  function startTrack(session: PracticeSession) {
    const typed = (minutes[session.session_id] ?? '5').trim()
    const value = typed === '' ? undefined : Number(typed)
    if (value !== undefined && !(Number.isFinite(value) && value > 0)) {
      setError('First minutes must be a number above 0, or blank for the whole video.')
      return
    }
    act(session.session_id, () =>
      practiceApi.track(session.session_id, {
        minutes: value,
        hand: hands[session.session_id] ?? 'right',
      }),
    )
  }

  function startRender(session: PracticeSession) {
    const typed = (rallies[session.session_id] ?? '5').trim()
    let choice: RenderChoice
    if (typed === '' || typed === 'all') choice = { mode: 'all' }
    else {
      const n = Number(typed)
      if (!Number.isInteger(n) || n < 1) {
        setError('Longest rallies must be a whole number from 1, or blank for every rally.')
        return
      }
      choice = { mode: 'longest', rallies: n }
    }
    act(session.session_id, () => practiceApi.render(session.session_id, choice))
  }

  if (sessions.length === 0) return null

  return (
    <section data-testid="practice-inbox">
      <div className="border-t border-[var(--color-line)] pt-6">
        <div className="flex items-baseline justify-between gap-6">
          <h2 className="h2 max-w-[20ch]">Wall practice</h2>
          <span className="eyebrow num shrink-0">From your phone</span>
        </div>
        <p className="lede mt-4 text-[15px]">
          Practice videos sent from the phone. Each is just for a look: tracked here for its own
          numbers and a skeleton overlay, never counted as a match. Tracking an hour of video
          takes hours of CPU, so start with the first few minutes. One heavy job runs at a time.
        </p>
      </div>

      {busyText && (
        <p className="mt-4 text-[13px] text-[var(--color-dim)]" data-testid="practice-busy">
          {busyText}
        </p>
      )}
      {error && (
        <p className="mt-4 text-[14px]" style={{ color: 'var(--color-loss)' }} role="alert">
          {error}
        </p>
      )}

      <div className="mt-6 space-y-4">
        {sessions.map((session) => {
          const id = session.session_id
          const track = session.track
          const render = session.render
          const label = jobLabel(track, 'track')
          const canStart = track.state !== 'running' && render.state !== 'running'
          return (
            <div key={id} className="panel-sunk p-5" data-testid="practice-session">
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <div className="min-w-0">
                  <p className="h3 break-words">Wall practice</p>
                  <p className="num mt-1 break-all text-[12px] text-[var(--color-dim)]">
                    {session.date} &middot; {session.video} &middot; {formatBytes(session.bytes)}
                    {track.launches > 1 && ` · run ${track.launches}`}
                  </p>
                  {session.note && <p className="mt-2 text-[14px]">{session.note}</p>}
                </div>
                <span className="eyebrow" style={{ color: label.color }} data-testid="practice-state">
                  {label.text}
                </span>
              </div>

              {track.state === 'running' && <Progress job={track} />}
              {track.error && (
                <p className="mt-3 break-words text-[13px]" style={{ color: 'var(--color-loss)' }}>
                  {track.error}
                </p>
              )}
              {track.state === 'interrupted' && (
                <p className="mt-3 text-[13px] text-[var(--color-dim)]">
                  The tracking process stopped without finishing (the computer or server
                  restarted). Resume starts it again from the beginning of the same range.
                </p>
              )}

              {canStart && (
                <fieldset className="mt-4" data-testid="practice-track-options">
                  <legend className="text-[13px]">
                    {track.state === 'done' ? 'Track again' : 'Track it'}
                  </legend>
                  <div className="mt-2 flex flex-wrap items-center gap-3 text-[13px]">
                    <label className="flex items-center gap-2">
                      First
                      <input
                        className="field num w-[5.5rem]"
                        inputMode="decimal"
                        aria-label="Track only the first minutes (blank for the whole video)"
                        data-testid="practice-minutes"
                        value={minutes[id] ?? '5'}
                        onChange={(e) => setMinutes((m) => ({ ...m, [id]: e.target.value }))}
                      />
                      minutes (blank: the whole video)
                    </label>
                    <label className="flex items-center gap-2">
                      Hand
                      <select
                        className="field"
                        value={hands[id] ?? 'right'}
                        onChange={(e) =>
                          setHands((h) => ({ ...h, [id]: e.target.value as 'right' | 'left' }))
                        }
                      >
                        <option value="right">Right</option>
                        <option value="left">Left</option>
                      </select>
                    </label>
                  </div>
                </fieldset>
              )}

              {session.summary_error && (
                <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>
                  {session.summary_error}
                </p>
              )}
              {session.summary && <Summary summary={session.summary} />}

              {track.state === 'done' && (
                <div className="mt-5 border-t border-[var(--color-line)] pt-4">
                  <p className="eyebrow">Skeleton overlay</p>
                  {render.state === 'running' && <Progress job={render} />}
                  {render.error && (
                    <p
                      className="mt-3 break-words text-[13px]"
                      style={{ color: 'var(--color-loss)' }}
                    >
                      {render.error}
                    </p>
                  )}
                  {session.overlay_url && render.state === 'done' && (
                    <video
                      className="mt-3 w-full rounded-[10px]"
                      controls
                      preload="metadata"
                      src={session.overlay_url}
                      data-testid="practice-overlay"
                    />
                  )}
                  {session.overlay_manifest && render.state === 'done' && (
                    <p className="num mt-2 text-[12px] text-[var(--color-dim)]">
                      {String(session.overlay_manifest.resolution ?? '')} &middot;{' '}
                      {String(session.overlay_manifest.duration_seconds ?? '?')} s &middot;{' '}
                      {String(session.overlay_manifest.frames_written ?? '?')} frames
                      {Array.isArray(session.overlay_manifest.notes) &&
                        (session.overlay_manifest.notes as unknown[]).map((note) => (
                          <span key={String(note)} className="block">
                            {String(note)}
                          </span>
                        ))}
                    </p>
                  )}
                  {canStart && render.state !== 'done' && (
                    <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
                      Rallies only, with a short title card between them. Rendering takes about
                      a quarter of a second per frame on this laptop: the 5 longest rallies are
                      a few minutes; every rally of a 12-minute session is roughly 30-60 minutes.
                    </p>
                  )}
                  {canStart && (
                    <label className="mt-3 flex flex-wrap items-center gap-2 text-[13px]">
                      Longest
                      <input
                        className="field num w-[4.5rem]"
                        inputMode="numeric"
                        aria-label="How many of the longest rallies to render (blank for every rally)"
                        value={rallies[id] ?? '5'}
                        onChange={(e) => setRallies((r) => ({ ...r, [id]: e.target.value }))}
                      />
                      rallies (blank: every rally)
                    </label>
                  )}
                </div>
              )}

              <div className="mt-4 flex flex-wrap gap-3">
                {canStart && (
                  <button
                    className="btn btn-sm"
                    data-testid="practice-start"
                    disabled={acting === id || Boolean(busyText)}
                    onClick={() => startTrack(session)}
                  >
                    {track.state === 'done' ? 'Track again' : 'Start'}
                  </button>
                )}
                {(track.state === 'failed' || track.state === 'interrupted') && (
                  <button
                    className="btn btn-ghost btn-sm"
                    disabled={acting === id || Boolean(busyText)}
                    onClick={() => act(id, () => practiceApi.resume(id, 'track'))}
                  >
                    Resume
                  </button>
                )}
                {track.state === 'done' && canStart && (
                  <button
                    className="btn btn-sm"
                    data-testid="practice-render"
                    disabled={acting === id || Boolean(busyText)}
                    onClick={() => startRender(session)}
                  >
                    {render.state === 'done' ? 'Render again' : 'Render skeleton overlay'}
                  </button>
                )}
                {track.state === 'done' && (
                  <a
                    className="btn btn-ghost btn-sm"
                    href={`#/practice-review/${encodeURIComponent(id)}`}
                    data-testid="practice-review-link"
                  >
                    Footage review (experimental)
                  </a>
                )}
                {(render.state === 'failed' || render.state === 'interrupted') && (
                  <button
                    className="btn btn-ghost btn-sm"
                    disabled={acting === id || Boolean(busyText)}
                    onClick={() => act(id, () => practiceApi.resume(id, 'render'))}
                  >
                    Resume rendering
                  </button>
                )}
                {canStart && (
                  <button
                    className="btn btn-ghost btn-sm"
                    disabled={acting === id}
                    onClick={() => {
                      if (
                        window.confirm(
                          'Remove this practice session from the laptop? Its video, tracking and overlay are deleted here; the phone keeps its own copy.',
                        )
                      ) {
                        act(id, () => practiceApi.remove(id))
                      }
                    }}
                  >
                    Remove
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
