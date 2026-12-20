import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { clock, fitPicture } from '../practice/reviewMath'
import CourtMap from './CourtMap'
import { drawMatchFrame } from './matchDraw'
import { matchReviewApi, STROKE_GROUPS, type MatchReviewDocument } from './matchReviewApi'
import { matchStatsAt } from './matchReviewMath'

/**
 * Footage review for a staged, tracked match (experimental). The recording
 * plays with where each shot landed drawn over it, a court map that fills
 * in as it plays, and running figures up to the moment on screen - all on
 * the video's own clock (requestVideoFrameCallback, else animation frames).
 * A point's winner is shown only once a person or the footage check has
 * confirmed it; nothing here is a result until review says so.
 */

interface Props {
  file: string
}

const WINNER_WORDS: Record<string, string> = {
  confirmed_human: 'confirmed by you',
  confirmed_footage: 'confirmed by the footage check',
}

export default function MatchReview({ file }: Props) {
  const [doc, setDoc] = useState<MatchReviewDocument | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [t, setT] = useState(0)
  const [fps, setFps] = useState<number | null>(null)
  const [undecodable, setUndecodable] = useState(false)
  const [videoFailed, setVideoFailed] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const docRef = useRef<MatchReviewDocument | null>(null)
  const shownT = useRef(-1)
  const frames = useRef({ count: 0, since: 0 })

  useEffect(() => {
    let live = true
    matchReviewApi
      .document(file)
      .then((next) => {
        if (!live) return
        docRef.current = next
        setDoc(next)
      })
      .catch((e: Error) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [file])

  const draw = useCallback((now: number, fromSeek = false) => {
    const video = videoRef.current
    const canvas = canvasRef.current
    const current = docRef.current
    if (!video || !current) return
    if (fromSeek || Math.abs(now - shownT.current) >= 0.05) {
      shownT.current = now
      setT(now)
    }
    const size = current.calibration?.image_size
    if (!canvas || !video.videoWidth) return
    const ratio = window.devicePixelRatio || 1
    const width = Math.round(canvas.clientWidth * ratio)
    const height = Math.round(canvas.clientHeight * ratio)
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, width, height)
    const fit = fitPicture(width, height, video.videoWidth, video.videoHeight, size?.[0] ?? video.videoWidth)
    canvas.dataset.landings = String(drawMatchFrame(ctx, current, now, fit))
    if (!video.paused && !document.hidden) {
      const f = frames.current
      f.count += 1
      const clockNow = performance.now()
      if (!f.since) f.since = clockNow
      if (clockNow - f.since >= 1000) {
        const rate = (f.count * 1000) / (clockNow - f.since)
        ;(window as unknown as { __matchReviewFps?: number }).__matchReviewFps = rate
        setFps(rate)
        f.count = 0
        f.since = clockNow
      }
    } else {
      frames.current = { count: 0, since: 0 }
    }
  }, [])

  // The drawing loop, on the video's own clock.
  useEffect(() => {
    const video = videoRef.current
    if (!video || !doc || !doc.video_available) return
    let stopped = false
    let handle = 0
    const withFrames = 'requestVideoFrameCallback' in HTMLVideoElement.prototype
    let lastTime = -1
    const tick = (_now: number, meta?: { mediaTime: number }) => {
      if (stopped) return
      const time = meta?.mediaTime ?? video.currentTime
      if (withFrames || time !== lastTime || !video.paused) draw(time)
      lastTime = time
      schedule()
    }
    const schedule = () => {
      if (withFrames) handle = video.requestVideoFrameCallback(tick)
      else handle = requestAnimationFrame((now) => tick(now))
    }
    schedule()
    const redraw = () => draw(video.currentTime, true)
    const check = () => {
      setVideoFailed(Boolean(video.error))
      setUndecodable(!video.error && video.readyState >= 2 && !video.videoWidth)
    }
    const loaded = () => {
      check()
      redraw()
    }
    // A backstop for when no frame is presented (an undecodable picture).
    const tickle = () => {
      if (!video.videoWidth) draw(video.currentTime)
    }
    // A hidden tab presents no frames; the rate restarts when it is seen again.
    const visible = () => {
      frames.current = { count: 0, since: 0 }
      if (!document.hidden) redraw()
    }
    video.addEventListener('seeked', redraw)
    video.addEventListener('loadeddata', loaded)
    video.addEventListener('canplay', loaded)
    video.addEventListener('timeupdate', tickle)
    video.addEventListener('error', check)
    document.addEventListener('visibilitychange', visible)
    const early = video.readyState >= 2 ? requestAnimationFrame(loaded) : 0
    const observer = new ResizeObserver(redraw)
    if (canvasRef.current) observer.observe(canvasRef.current)
    return () => {
      stopped = true
      cancelAnimationFrame(early)
      if (withFrames) video.cancelVideoFrameCallback(handle)
      else cancelAnimationFrame(handle)
      video.removeEventListener('seeked', redraw)
      video.removeEventListener('loadeddata', loaded)
      video.removeEventListener('canplay', loaded)
      video.removeEventListener('timeupdate', tickle)
      video.removeEventListener('error', check)
      document.removeEventListener('visibilitychange', visible)
      observer.disconnect()
    }
  }, [doc, draw])

  const playable = Boolean(doc?.video_available) && !videoFailed
  const seek = useCallback(
    (to: number) => {
      const video = videoRef.current
      if (video && playable) video.currentTime = Math.max(0, to)
      else setT(Math.max(0, to))
    },
    [playable],
  )

  if (error) {
    return (
      <main className="wrap py-10">
        <a className="link text-[13px]" href="#/">
          &larr; Back to Rally AI
        </a>
        <h1 className="h2 mt-4">Match footage review</h1>
        <p className="mt-3 text-[14px]" style={{ color: 'var(--color-loss)' }} data-testid="match-review-error">
          {error}
        </p>
      </main>
    )
  }
  if (!doc) {
    return (
      <main className="wrap py-10">
        <p className="eyebrow">Match footage review</p>
        <p className="mt-3 text-[14px] text-[var(--color-dim)]">Loading the match&hellip;</p>
      </main>
    )
  }

  const now = matchStatsAt(doc, t)
  const { host, guest } = doc.players
  const p = doc.points
  const currentIndex = now.current_point === null ? -1 : p.id.indexOf(now.current_point)
  const served = now.serve.first_in + now.serve.first_out
  // Without a recording the slider must reach every point and every shot.
  const lastEnd = p.end.reduce<number>((m, e, i) => Math.max(m, e ?? p.start[i] ?? 0), 0)
  const lastShot = doc.shots.t.reduce<number>((m, v) => Math.max(m, v ?? 0), 0)
  const span = Math.max(doc.video.duration ?? 0, lastEnd, lastShot) + 1
  const noVideo = !doc.video_available || videoFailed
  const strokeTotal = STROKE_GROUPS.reduce((n, g) => n + now.strokes[g], 0)

  const tiles: [string, string, string][] = [
    [
      'points',
      'Points so far',
      `${now.points_started} of ${doc.counts.points}${
        now.points_no_time ? ` (${now.points_no_time} with no time recorded)` : ''
      }`,
    ],
    [
      'rally',
      'This point',
      currentIndex < 0
        ? 'between points'
        : `${now.rally_shots} shot${now.rally_shots === 1 ? '' : 's'} so far (set ${p.set[currentIndex]}, game ${p.game[currentIndex]})`,
    ],
    ['shots', 'Shots in points', `${now.shots} of ${doc.counts.shots}`],
    [
      'serve',
      `${host}'s first serve`,
      served
        ? `${now.serve.first_in} in of ${served} seen (${Math.round((100 * now.serve.first_in) / served)}%)${
            now.serve.first_unknown ? `, ${now.serve.first_unknown} unknown` : ''
          }`
        : now.serve.first_unknown
          ? `${now.serve.first_unknown} unknown`
          : '—',
    ],
    [
      'won',
      'Points won (confirmed)',
      now.confirmed.won + now.confirmed.lost
        ? `${now.confirmed.won} won, ${now.confirmed.lost} lost; ${now.confirmed.awaiting} awaiting review`
        : `none confirmed yet; ${now.confirmed.awaiting} awaiting review`,
    ],
  ]

  return (
    <main className="wrap pb-16 pt-8" data-testid="match-review" data-t={t.toFixed(3)}>
      <a className="link text-[13px]" href="#/">
        &larr; Back to Rally AI
      </a>
      <div className="mt-4 flex flex-wrap items-baseline justify-between gap-3">
        <h1 className="h2">Match footage review</h1>
        <span className="eyebrow" style={{ color: 'var(--color-accent-deep)' }} data-testid="match-review-experimental">
          Experimental
        </span>
      </div>
      <p className="lede mt-2 max-w-[70ch]">
        {host} against {guest}: the recording with what the tracker read drawn over it - where
        each shot landed, and the shot just hit - and the figures up to the moment on screen.
        This is the tracker&apos;s reading before review; a point&apos;s winner appears only once
        you (or the footage check) have confirmed it.
      </p>
      <p className="num mt-2 break-all text-[12px] text-[var(--color-dim)]">
        {doc.video.name ?? 'no recording'} &middot; {doc.json_filename}
        {doc.counts.corrected_shots ? ` · ${doc.counts.corrected_shots} shots corrected in review` : ''}
      </p>

      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0">
          {doc.video_available ? (
            <div className="relative overflow-hidden rounded-[10px] bg-[var(--color-navy)]">
              <video
                ref={videoRef}
                className="block aspect-video w-full"
                src={doc.video.url}
                controls
                playsInline
                preload="auto"
                data-testid="match-review-video"
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
                data-testid="match-review-canvas"
                aria-label="Where each shot landed, drawn over the recording"
              />
            </div>
          ) : null}
          {noVideo && (
            <div className="panel-sunk mt-3 p-4" data-testid="match-review-novideo">
              <p className="text-[13px]">
                {videoFailed
                  ? 'The recording could not be loaded.'
                  : `No recording to play: ${doc.video_problem ?? 'it was not found'}.`}{' '}
                The figures and the court map still work - move through the match with the slider.
              </p>
              <input
                type="range"
                className="mt-3 w-full"
                min={0}
                max={Math.ceil(span)}
                step={1}
                value={Math.min(t, Math.ceil(span))}
                onChange={(e) => setT(Number(e.target.value))}
                aria-label="Time in the match"
                data-testid="match-review-slider"
              />
            </div>
          )}
          {undecodable && (
            <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }} data-testid="match-review-undecodable">
              This browser cannot show this recording&apos;s picture (iPhone video is often HEVC,
              which needs Edge or Chrome with HEVC support on this computer). The figures and the
              court map still follow the video&apos;s clock.
            </p>
          )}
          {!noVideo && (
            <div className="mt-3 flex flex-wrap items-center gap-2 text-[12px]">
              <span className="text-[var(--color-dim)]">
                Over the video: where each shot landed (1.5 s), the shot just hit (1.2 s).
                {doc.calibration ? '' : ' No court calibration, so landings are on the map only.'}
              </span>
              <span className="num ml-auto text-[var(--color-dim)]" data-testid="match-review-fps">
                {fps === null ? 'drawing on the video clock' : `drawing ${fps.toFixed(0)} frames/s`}
              </span>
            </div>
          )}

          <section className="panel mt-6 p-5">
            <CourtMap doc={doc} t={t} />
          </section>
        </div>

        <aside className="panel h-fit p-5" aria-label="The match up to now" data-testid="match-review-stats">
          <p className="eyebrow">Up to {clock(t)}</p>
          <dl className="mt-3 grid grid-cols-1 gap-3">
            {tiles.map(([key, label, value]) => (
              <div key={key} data-stat={key}>
                <dt className="text-[12px] text-[var(--color-dim)]">{label}</dt>
                <dd className="num text-[15px]">{value}</dd>
              </div>
            ))}
          </dl>
          <p className="eyebrow mt-5">{host}&apos;s strokes so far</p>
          <ul className="mt-2 grid grid-cols-2 gap-1 text-[13px]" data-testid="match-review-strokes">
            {STROKE_GROUPS.map((g) => (
              <li key={g} className="num" data-stroke={g}>
                {g} {now.strokes[g]}
                {strokeTotal ? ` (${Math.round((100 * now.strokes[g]) / strokeTotal)}%)` : ''}
              </li>
            ))}
          </ul>
          <p className="mt-4 text-[12px] leading-relaxed text-[var(--color-dim)]">
            &ldquo;Unknown&rdquo; is a shot the tracker could not name. Serve figures count only
            serves whose result was read; the rest are unknown. No ball speed is measured.
          </p>
          {doc.notes.length > 0 && (
            <details className="mt-4 text-[12px]">
              <summary className="cursor-pointer">Tracker notes ({doc.notes.length})</summary>
              <ul className="mt-2 list-disc pl-4 text-[var(--color-dim)]">
                {doc.notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </details>
          )}
          <details className="mt-2 text-[12px]">
            <summary className="cursor-pointer">Not measured</summary>
            <ul className="mt-2 list-disc pl-4 text-[var(--color-dim)]">
              {doc.not_measured.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          </details>
        </aside>
      </div>

      <PointsTable doc={doc} currentIndex={currentIndex} onSeek={seek} />
    </main>
  )
}

/** Every point, its start (a link that seeks there) and a winner only once confirmed. */
const PointsTable = memo(function PointsTable({
  doc,
  currentIndex,
  onSeek,
}: {
  doc: MatchReviewDocument
  currentIndex: number
  onSeek: (t: number) => void
}) {
  const p = doc.points
  const { host, guest } = doc.players
  return (
    <section className="panel mt-6 p-5" aria-label="Points">
      <p className="eyebrow">Points ({doc.counts.points})</p>
      <div className="mt-3 max-h-[420px] overflow-auto">
        <table className="w-full text-left text-[13px]" data-testid="match-review-points">
          <thead className="text-[11px] text-[var(--color-dim)]">
            <tr>
              <th className="py-1 pr-3 font-normal">Point</th>
              <th className="py-1 pr-3 font-normal">Starts</th>
              <th className="py-1 pr-3 font-normal">Server</th>
              <th className="py-1 pr-3 font-normal">Shots</th>
              <th className="py-1 font-normal">Winner</th>
            </tr>
          </thead>
          <tbody>
            {p.id.map((id, i) => {
              const confirmed = WINNER_WORDS[p.status[i]]
              const winner = p.winner[i]
              return (
                <tr
                  key={id}
                  data-point={id}
                  className={i === currentIndex ? 'bg-[var(--color-paper-3)]' : undefined}
                >
                  <td className="num py-1 pr-3">
                    set {p.set[i]} &middot; game {p.game[i]}
                  </td>
                  <td className="num py-1 pr-3">
                    {p.start[i] === null ? (
                      <span className="text-[var(--color-dim)]">no time recorded</span>
                    ) : (
                      <button className="link" onClick={() => onSeek((p.start[i] ?? 0) - 2)}>
                        {clock(p.start[i] ?? 0)}
                      </button>
                    )}
                  </td>
                  <td className="py-1 pr-3">{p.server[i] === 'host' ? host : guest}</td>
                  <td className="num py-1 pr-3">{p.rally_length[i] ?? '?'}</td>
                  <td className="py-1" data-winner={confirmed && winner !== null ? String(winner) : 'none'}>
                    {confirmed && winner !== null ? (
                      `${winner ? host : guest} (${confirmed})`
                    ) : (
                      <span className="text-[var(--color-dim)]">
                        {p.status[i] === 'unknown' ? 'no confident winner' : 'awaiting review'}
                      </span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
})
