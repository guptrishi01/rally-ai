import { useCallback, useEffect, useState } from 'react'
import { api, ApiError } from '../api'
import type { HighlightStatus } from '../types'

/**
 * A match's raw data downloads, its rendered highlight reels, and a "make a
 * reel" action. Reels are cut from the original recording using Rally AI's
 * own tracking; when one cannot be made (no tracking, no recording on disk)
 * the reason is shown instead of the button. Rendering runs on the server;
 * this polls its progress every two seconds while it runs. No animation, so
 * nothing here needs a reduced-motion fallback.
 */
export default function HighlightsPanel({ matchId }: { matchId: number }) {
  const [status, setStatus] = useState<HighlightStatus | null>(null)
  const [selection, setSelection] = useState<'longest' | 'break_points'>('longest')
  const [overlay, setOverlay] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // A failed status request, apart from a failed action: the next status
  // that loads clears it, so no stale error sits beside fresh status.
  const [loadError, setLoadError] = useState<string | null>(null)

  const load = useCallback(
    () =>
      api
        .highlights(matchId)
        .then((fresh) => {
          setStatus(fresh)
          setLoadError(null)
        })
        .catch((err) => {
          setLoadError(err instanceof ApiError ? err.message : 'Could not load highlights.')
        }),
    [matchId],
  )

  useEffect(() => {
    void load()
  }, [load])

  const running = status?.job?.state === 'running'
  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => void load(), 2000)
    return () => window.clearInterval(timer)
  }, [running, load])

  async function make() {
    setError(null)
    try {
      await api.startHighlights(matchId, { selection, overlay })
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not start the reel.')
    }
  }

  const progress = status?.job?.progress
  const share =
    progress && progress.frames_total > 0 ? progress.frames_done / progress.frames_total : null

  return (
    <div className="border-t border-[var(--color-line)] px-5 pb-5 pt-4">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <span className="eyebrow">Raw data</span>
        <a className="link num text-[12px]" href={api.exportUrl(matchId, 'json')} download>
          JSON
        </a>
        <a className="link num text-[12px]" href={api.exportUrl(matchId, 'csv')} download>
          CSV
        </a>
      </div>

      {status && status.renders.length > 0 && (
        <ul className="mt-4 space-y-3">
          {status.renders.map((reel) => (
            <li key={reel.output}>
              <video
                src={reel.url}
                controls
                preload="metadata"
                playsInline
                className="aspect-video w-full rounded-[8px] bg-[var(--color-ink)]"
              />
              <p className="num mt-1 text-[12px] text-[var(--color-dim)]">
                {reel.resolution} · {reel.duration_seconds.toFixed(1)} s
                {reel.overlay ? ' · overlay' : ' · stream copy'}
                {reel.decode_errors.length > 0 && ' · decode errors'}
              </p>
            </li>
          ))}
        </ul>
      )}

      {status && !status.available && status.reason && (
        <p className="mt-3 text-[13px] text-[var(--color-dim)]">{status.reason}</p>
      )}

      {status?.available && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <select
            className="field"
            aria-label="Which points"
            value={selection}
            onChange={(event) => setSelection(event.target.value as 'longest' | 'break_points')}
            disabled={running}
          >
            <option value="longest">Longest rallies</option>
            <option value="break_points">Break points</option>
          </select>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={overlay}
              onChange={(event) => setOverlay(event.target.checked)}
              disabled={running}
            />
            <span className="field-label">Overlay</span>
          </label>
          <button type="button" className="btn btn-sm" onClick={make} disabled={running}>
            Make highlight reel
          </button>
        </div>
      )}

      {running && (
        <div className="mt-3" role="status">
          <p className="num text-[12px] text-[var(--color-dim)]">
            {progress?.message ?? 'Starting…'}
          </p>
          {share !== null && (
            <div className="mt-1 h-1 w-full bg-[var(--color-line)]">
              <div className="h-1 bg-[var(--color-accent)]" style={{ width: `${share * 100}%` }} />
            </div>
          )}
        </div>
      )}
      {status?.job?.state === 'failed' && (
        <p className="mt-3 text-[13px] text-[var(--color-loss)]">{status.job.error}</p>
      )}
      {error && <p className="mt-3 text-[13px] text-[var(--color-loss)]">{error}</p>}
      {loadError && (
        <p className="mt-3 text-[13px] text-[var(--color-loss)]" data-testid="highlights-load-error">
          {loadError}{' '}
          <button type="button" className="link" onClick={() => void load()}>
            Try again
          </button>
        </p>
      )}
    </div>
  )
}
