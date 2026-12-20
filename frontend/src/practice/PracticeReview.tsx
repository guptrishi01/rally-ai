import { useCallback, useEffect, useRef, useState } from 'react'
import ImpactMap from './ImpactMap'
import { reviewApi, type ReviewDocument, type ReviewWindow } from './reviewApi'
import { drawFrame, type Layers } from './reviewDraw'
import { clock, fitPicture, statsAt, type Fit } from './reviewMath'
import { failedAgain, isCurrent, loadFailureView, mayFetch, pollStep, type WindowFailure } from './reviewPoll'

/**
 * Footage review (experimental) for a tracked wall-practice session.
 *
 * Plays the original recording and draws over it, in the browser, on a
 * canvas driven by the video's own clock (requestVideoFrameCallback, or
 * requestAnimationFrame where the browser has none): the skeleton, the
 * ball, each hit with its stroke, and the wall impacts so far. Beside it,
 * the session's statistics up to this moment; at the end they are the
 * session summary. Nothing is re-encoded, so scrubbing is instant. No ball
 * speed is shown anywhere: practice mode measures none.
 */

const WINDOW_SECONDS = 30

interface Props {
  sessionId: string
}

type Corner = [number, number]

export default function PracticeReview({ sessionId }: Props) {
  const [doc, setDoc] = useState<ReviewDocument | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [t, setT] = useState(0)
  const [layers, setLayers] = useState<Layers>({ skeleton: true, ball: true, impacts: true })
  const [fps, setFps] = useState<number | null>(null)
  const [still, setStill] = useState<HTMLCanvasElement | null>(null)
  const [corners, setCorners] = useState<Corner[] | null>(null)
  const [size, setSize] = useState({ width: '', height: '', bottom: '0' })
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [scope, setScope] = useState<'rallies' | 'all'>('rallies')
  const [undecodable, setUndecodable] = useState(false)
  const [overlayFailed, setOverlayFailed] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const docRef = useRef<ReviewDocument | null>(null)
  const layersRef = useRef(layers)
  const cornersRef = useRef<Corner[] | null>(null)
  const windows = useRef(new Map<number, ReviewWindow>())
  const pending = useRef(new Set<number>())
  // Windows that failed to load, each with when it may be asked for again.
  const failed = useRef(new Map<number, WindowFailure>())
  // Counts each time the windows are dropped: an answer asked for before is stale.
  const generation = useRef(0)
  const fitRef = useRef<Fit | null>(null)
  const shownT = useRef(-1)
  const frames = useRef({ count: 0, since: 0 })
  const stillTaken = useRef(false)
  // A window arriving while the video is paused redraws through this.
  const redrawPaused = useRef<() => void>(() => undefined)

  // `forced`: the reviewer changed something (wall marks, a run started), so
  // the document is taken whatever a poll would have kept.
  const load = useCallback(
    (forced = false) => {
      reviewApi
        .document(sessionId)
        .then((next) => {
          setError(null)
          const previous = docRef.current
          const step = pollStep(previous, next, forced)
          if (step === 'same') return
          if (step === 'job' && previous) {
            // Only the run's progress moved: the overlay data is unchanged.
            const merged = { ...previous, skeleton_job: next.skeleton_job }
            docRef.current = merged
            setDoc(merged)
            return
          }
          if (step === 'replace-and-clear') {
            generation.current += 1
            windows.current.clear()
            pending.current.clear()
            failed.current.clear()
            setOverlayFailed(false)
          }
          docRef.current = next
          setDoc(next)
        })
        .catch((e: Error) => setError(e.message))
    },
    [sessionId],
  )

  useEffect(() => {
    load()
  }, [load])

  // While the skeleton is being computed, look again every few seconds.
  const running = doc?.skeleton_job.state === 'running'
  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => load(), 3000)
    return () => window.clearInterval(timer)
  }, [running, load])

  const draw = useCallback((now: number, fromSeek = false) => {
    const video = videoRef.current
    const canvas = canvasRef.current
    const current = docRef.current
    if (!video || !current) return
    // Counters follow the video's clock - even when this browser cannot
    // decode the picture - and a seek lands on exactly its own time.
    if (fromSeek || Math.abs(now - shownT.current) >= 0.05) {
      shownT.current = now
      setT(now)
    }
    if (!canvas || !current.frame_size || !video.videoWidth) return
    const ratio = window.devicePixelRatio || 1
    const width = Math.round(canvas.clientWidth * ratio)
    const height = Math.round(canvas.clientHeight * ratio)
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const fit = fitPicture(width, height, video.videoWidth, video.videoHeight, current.frame_size[0])
    fitRef.current = fit
    ctx.clearRect(0, 0, width, height)
    // The window holding `now`, fetched once; the next one fetched ahead.
    const key = Math.floor(now / WINDOW_SECONDS)
    for (const k of [key, key + 1]) {
      if (k < 0 || windows.current.has(k) || pending.current.has(k)) continue
      // A window that failed is left alone for a while, not asked for every frame.
      if (!mayFetch(failed.current.get(k), performance.now())) continue
      const asked = generation.current
      pending.current.add(k)
      reviewApi
        .window(sessionId, k * WINDOW_SECONDS, (k + 1) * WINDOW_SECONDS)
        .then((w) => {
          // Asked for before the windows were dropped: it describes the old data.
          if (!isCurrent(asked, generation.current)) return
          windows.current.set(k, w)
          failed.current.delete(k)
          pending.current.delete(k)
          setOverlayFailed(failed.current.size > 0)
          redrawPaused.current()
        })
        .catch(() => {
          if (!isCurrent(asked, generation.current)) return
          const failure = failedAgain(failed.current.get(k), performance.now())
          failed.current.set(k, failure)
          pending.current.delete(k)
          setOverlayFailed(true)
          // A paused video presents no frame to retry on: look again when the wait is over.
          window.setTimeout(() => redrawPaused.current(), failure.retryAt - performance.now() + 20)
        })
    }
    const drew = drawFrame(ctx, current, windows.current.get(key) ?? null, now, fit, layersRef.current)
    canvas.dataset.skeleton = drew ? 'drawn' : 'none'
    const marks = cornersRef.current
    if (marks) {
      ctx.save()
      ctx.strokeStyle = '#1d66bf'
      ctx.fillStyle = '#1d66bf'
      ctx.lineWidth = 2
      ctx.beginPath()
      marks.forEach(([x, y], i) => {
        const px = fit.offsetX + (x * current.frame_size![0]) / video.videoWidth * fit.scale
        const py = fit.offsetY + (y * current.frame_size![0]) / video.videoWidth * fit.scale
        if (i === 0) ctx.moveTo(px, py)
        else ctx.lineTo(px, py)
        ctx.fillRect(px - 4, py - 4, 8, 8)
      })
      if (marks.length === 4) ctx.closePath()
      ctx.stroke()
      ctx.restore()
    }
    if (!video.paused && !document.hidden) {
      const f = frames.current
      f.count += 1
      const clockNow = performance.now()
      if (!f.since) f.since = clockNow
      if (clockNow - f.since >= 1000) {
        const rate = (f.count * 1000) / (clockNow - f.since)
        ;(window as unknown as { __practiceReviewFps?: number }).__practiceReviewFps = rate
        setFps(rate)
        f.count = 0
        f.since = clockNow
      }
    } else {
      frames.current = { count: 0, since: 0 }
    }
  }, [sessionId])

  // The drawing loop, on the video's own clock.
  useEffect(() => {
    const video = videoRef.current
    if (!video || !doc) return
    redrawPaused.current = () => {
      if (video.paused) draw(video.currentTime, true)
    }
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
    // A file the browser opens but cannot decode (HEVC without support,
    // say) loads with no picture: say so rather than draw over nothing.
    const check = () => setUndecodable(Boolean(video.error) || (video.readyState >= 2 && !video.videoWidth))
    const snapshot = () => {
      check()
      redraw()
      if (stillTaken.current || !video.videoWidth) return
      const copy = document.createElement('canvas')
      copy.width = 640
      copy.height = Math.round((640 * video.videoHeight) / video.videoWidth)
      const g = copy.getContext('2d')
      if (!g) return
      g.drawImage(video, 0, 0, copy.width, copy.height)
      // WebKit can hand back an empty copy before a frame is presented:
      // keep it only if it holds a picture, else try again on the next seek.
      const sample = g.getImageData(0, 0, copy.width, copy.height).data
      let lit = false
      for (let i = 3; i < sample.length && !lit; i += 4 * 97) lit = sample[i] > 0
      if (!lit) return
      stillTaken.current = true
      setStill(copy)
    }
    const seeked = () => {
      redraw()
      if (!stillTaken.current) snapshot()
    }
    video.addEventListener('seeked', seeked)
    video.addEventListener('canplay', snapshot)
    // A backstop for when no frame is presented (an undecodable picture).
    const tickle = () => {
      if (!video.videoWidth) draw(video.currentTime)
    }
    video.addEventListener('timeupdate', tickle)
    video.addEventListener('loadeddata', snapshot)
    video.addEventListener('error', check)
    // A hidden tab presents no frames; the rate restarts when it is seen again.
    const visible = () => {
      frames.current = { count: 0, since: 0 }
      if (!document.hidden) redraw()
    }
    document.addEventListener('visibilitychange', visible)
    // Already loaded (a remount): take the still on the next frame, not inside the effect.
    const early = video.readyState >= 2 ? requestAnimationFrame(snapshot) : 0
    const observer = new ResizeObserver(redraw)
    if (canvasRef.current) observer.observe(canvasRef.current)
    return () => {
      stopped = true
      cancelAnimationFrame(early)
      if (withFrames) video.cancelVideoFrameCallback(handle)
      else cancelAnimationFrame(handle)
      video.removeEventListener('seeked', seeked)
      video.removeEventListener('canplay', snapshot)
      video.removeEventListener('timeupdate', tickle)
      video.removeEventListener('loadeddata', snapshot)
      video.removeEventListener('error', check)
      document.removeEventListener('visibilitychange', visible)
      observer.disconnect()
    }
  }, [doc, draw])

  function toggle(layer: keyof Layers) {
    const next = { ...layers, [layer]: !layers[layer] }
    layersRef.current = next
    setLayers(next)
    const video = videoRef.current
    if (video) draw(video.currentTime, true)
  }

  function startMarking() {
    videoRef.current?.pause()
    cornersRef.current = []
    setCorners([])
  }

  function clickCorner(event: React.MouseEvent<HTMLCanvasElement>) {
    const video = videoRef.current
    const canvas = canvasRef.current
    const fit = fitRef.current
    const marks = cornersRef.current
    if (!video || !canvas || !fit || !marks || marks.length >= 4 || !doc?.frame_size) return
    const rect = canvas.getBoundingClientRect()
    const ratio = canvas.width / rect.width
    const x = ((event.clientX - rect.left) * ratio - fit.offsetX) / fit.scale
    const y = ((event.clientY - rect.top) * ratio - fit.offsetY) / fit.scale
    // Processed pixels to the recording's own pixels, which wall marks are given in.
    const full = video.videoWidth / doc.frame_size[0]
    const next = [...marks, [Math.round(x * full), Math.round(y * full)] as Corner]
    cornersRef.current = next
    setCorners(next)
    draw(video.currentTime, true)
  }

  async function act(call: () => Promise<unknown>) {
    setBusy(true)
    setActionError(null)
    try {
      await call()
      load(true)
    } catch (e) {
      setActionError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function saveMarks() {
    const video = videoRef.current
    if (!video || !corners || corners.length !== 4) return
    act(async () => {
      await reviewApi.saveWallMarks(sessionId, {
        corners,
        width_m: Number(size.width),
        height_m: Number(size.height),
        bottom_m: Number(size.bottom || 0),
        image_size: [video.videoWidth, video.videoHeight],
      })
      cornersRef.current = null
      setCorners(null)
    })
  }

  // A failed load takes the page only when there is nothing loaded to keep
  // showing; over a loaded session it is a notice, and the video stays put.
  if (error && loadFailureView(doc !== null) === 'page') {
    return (
      <main className="wrap py-10">
        <a className="link text-[13px]" href="#/">
          &larr; Back to Rally AI
        </a>
        <h1 className="h2 mt-4">Footage review</h1>
        <p className="mt-3 text-[14px]" style={{ color: 'var(--color-loss)' }} data-testid="review-error">
          {error}
        </p>
        <button
          className="btn btn-sm mt-4"
          onClick={() => {
            setError(null)
            load()
          }}
          data-testid="review-retry"
        >
          Try again
        </button>
      </main>
    )
  }
  if (!doc) {
    return (
      <main className="wrap py-10">
        <p className="eyebrow">Footage review</p>
        <p className="mt-3 text-[14px] text-[var(--color-dim)]">Loading the session&hellip;</p>
      </main>
    )
  }

  const now = statsAt(doc, t)
  const strokes = now.strokes
  const sides = now.sides
  const volleys = (strokes['Forehand Volley'] ?? 0) + (strokes['Backhand Volley'] ?? 0)
  const inferredHits = now.hitsByProvenance.inferred ?? 0
  const job = doc.skeleton_job
  const share = doc.stroke_share
  const tiles: [string, string, string][] = [
    ['hits', 'Hits so far', inferredHits ? `${now.hits} (${inferredHits} inferred)` : `${now.hits}`],
    [
      'rally',
      'Current rally',
      now.currentRally === null ? 'between rallies' : `${now.currentRallyHits} hit${now.currentRallyHits === 1 ? '' : 's'}`,
    ],
    ['rallies', 'Rallies so far', `${now.rallies}`],
    ['longest', 'Longest rally', `${now.longest} hit${now.longest === 1 ? '' : 's'}`],
    [
      'tempo',
      'Time between hits',
      now.tempo && now.tempo.median !== null
        ? `${now.tempo.median.toFixed(2)} s median (IQR ${now.tempo.iqr?.toFixed(2)} s, n ${now.tempo.n})`
        : '—',
    ],
    ['active', 'Active time (in rallies)', clock(now.activeSeconds)],
  ]

  return (
    <main className="wrap pb-16 pt-8" data-testid="practice-review" data-t={t.toFixed(3)}>
      <a className="link text-[13px]" href="#/">
        &larr; Back to Rally AI
      </a>
      <div className="mt-4 flex flex-wrap items-baseline justify-between gap-3">
        <h1 className="h2">Footage review</h1>
        <span className="eyebrow" style={{ color: 'var(--color-accent-deep)' }}>
          Experimental
        </span>
      </div>
      <p className="lede mt-2 max-w-[70ch]">
        The recording with what the tracker read drawn over it, live: your skeleton, the ball,
        each hit and its stroke, and where the ball struck the wall. The numbers beside it are
        this session&apos;s own, up to the moment on screen. Practice only - nothing here counts
        towards your match statistics, and no ball speed is measured.
      </p>
      <p className="num mt-2 break-all text-[12px] text-[var(--color-dim)]">
        {doc.video_name} &middot; tracked {doc.range[0].toFixed(1)}-{doc.range[1].toFixed(1)} s
      </p>

      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0">
          <div className="relative overflow-hidden rounded-[10px] bg-[var(--color-navy)]">
            <video
              ref={videoRef}
              className="block aspect-video w-full"
              src={doc.video_url}
              controls
              playsInline
              preload="auto"
              data-testid="review-video"
            />
            <canvas
              ref={canvasRef}
              className="absolute inset-0 h-full w-full"
              style={{
                pointerEvents: corners && corners.length < 4 ? 'auto' : 'none',
                cursor: corners ? 'crosshair' : undefined,
              }}
              onClick={clickCorner}
              data-testid="review-canvas"
              aria-label="Skeleton, ball, hits and wall impacts drawn over the recording"
            />
          </div>
          {error && (
            <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }} role="status" data-testid="review-refresh-error">
              The session could not be refreshed ({error}). What is shown is the last copy loaded.{' '}
              <button className="link" onClick={() => load()}>
                Try again
              </button>
            </p>
          )}
          {overlayFailed && (
            <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }} role="status" data-testid="review-overlay-error">
              Some overlay data could not be loaded, so the skeleton and ball are missing for part
              of the recording. It is asked for again after a short wait.
            </p>
          )}
          {undecodable && (
            <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }} data-testid="review-undecodable">
              This browser cannot show this recording&apos;s picture (iPhone video is often HEVC,
              which needs Edge or Chrome with HEVC support on this computer). The statistics and
              wall impacts below still follow the video&apos;s clock; the burned-in skeleton overlay
              on the practice card is the fallback.
            </p>
          )}
          <div className="mt-3 flex flex-wrap items-center gap-2 text-[12px]" role="group" aria-label="Layers">
            {(['skeleton', 'ball', 'impacts'] as const).map((layer) => (
              <button
                key={layer}
                className={`btn btn-sm ${layers[layer] ? '' : 'btn-ghost'}`}
                aria-pressed={layers[layer]}
                onClick={() => toggle(layer)}
              >
                {layer === 'skeleton' ? 'Skeleton' : layer === 'ball' ? 'Ball' : 'Wall impacts'}
              </button>
            ))}
            <span className="num ml-auto text-[var(--color-dim)]" data-testid="review-fps">
              {fps === null ? 'drawing on the video clock' : `drawing ${fps.toFixed(0)} frames/s`}
            </span>
          </div>
          <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
            Solid: found in this frame. Dashed: interpolated between two pose frames at most{' '}
            {doc.skeleton.max_gap_seconds ?? 0.25} s apart. Ball: filled where seen, dashed where
            bridged. A hit&apos;s label stays 0.8 s; &ldquo;(inferred)&rdquo; marks a hit
            concluded rather than seen.
          </p>
        </div>

        <aside className="panel p-5" aria-label="This session up to now" data-testid="review-stats">
          <p className="eyebrow">Up to {clock(t)}</p>
          <dl className="mt-3 grid grid-cols-1 gap-3">
            {tiles.map(([key, label, value]) => (
              <div key={key} className="border-b border-[var(--color-line)] pb-2">
                <dt className="text-[12px] text-[var(--color-dim)]">{label}</dt>
                <dd className="num text-[18px]" data-testid={`stat-${key}`}>
                  {value}
                </dd>
              </div>
            ))}
            <div className="border-b border-[var(--color-line)] pb-2">
              <dt className="text-[12px] text-[var(--color-dim)]">Strokes (named)</dt>
              <dd className="num text-[14px]" data-testid="stat-strokes">
                forehand {strokes.Forehand ?? 0} &middot; backhand {strokes.Backhand ?? 0}{' '}
                &middot; volley {volleys} &middot; overhead {strokes.Overhead ?? 0} &middot; unknown{' '}
                {strokes.unknown ?? 0}
              </dd>
            </div>
            <div className="border-b border-[var(--color-line)] pb-2">
              <dt className="text-[12px] text-[var(--color-dim)]">Side of the body</dt>
              <dd className="num text-[14px]" data-testid="stat-sides">
                forehand {sides.forehand ?? 0} &middot; backhand {sides.backhand ?? 0} &middot;
                not told {sides['not told'] ?? 0}
              </dd>
            </div>
            <div>
              <dt className="text-[12px] text-[var(--color-dim)]">Wall</dt>
              <dd className="num text-[14px]" data-testid="stat-impacts">
                {now.impacts} impacts drawn &middot; {now.wallRebounds} rebounds staged
              </dd>
            </div>
          </dl>
          <p className="mt-3 text-[12px] leading-relaxed text-[var(--color-dim)]">
            Stroke named for {share.total - share.unknown} of {share.total} hits in this session
            ({share.unknown} unknown). Unknown is counted as unknown, never guessed.
          </p>
        </aside>
      </div>

      <section className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="panel min-w-0 p-5">
          <ImpactMap doc={doc} t={t} still={still} />
        </div>
        <div className="flex flex-col gap-6">
          <div className="panel p-5" data-testid="skeleton-panel">
            <p className="eyebrow">Skeleton</p>
            {doc.skeleton.available ? (
              <p className="num mt-2 text-[12px] leading-relaxed">
                {doc.skeleton.keyframes} pose frames at {doc.skeleton.pose_hz} a second over{' '}
                {doc.skeleton.scope === 'all' ? 'the whole range' : 'the rallies (1 s either side)'}
                ; the player found in {doc.skeleton.found} of {doc.skeleton.runs} runs,{' '}
                {doc.skeleton.no_player_box} frames with no tracked player box.{' '}
                {doc.skeleton.model}
              </p>
            ) : (
              <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
                Not computed yet. The pose model runs on your box as the session tracked it, about
                15 times a second; it is the laptop&apos;s one heavy job while it runs (minutes for
                the rallies of a short session, longer for a whole hour).
              </p>
            )}
            {job.state === 'running' && (
              <p className="num mt-2 text-[12px]" data-testid="skeleton-progress">
                Computing&hellip; {job.progress ? `${job.progress.percent}% - ${job.progress.message}` : ''}
              </p>
            )}
            {job.state === 'failed' && job.error && (
              <p className="mt-2 break-words text-[12px]" style={{ color: 'var(--color-loss)' }}>
                {job.error}
              </p>
            )}
            {job.state !== 'running' && doc.tracks && (
              <div className="mt-3 flex flex-wrap items-center gap-2 text-[12px]">
                <select
                  className="field"
                  value={scope}
                  aria-label="What to compute the skeleton for"
                  onChange={(e) => setScope(e.target.value as 'rallies' | 'all')}
                >
                  <option value="rallies">Rallies only</option>
                  <option value="all">Whole range</option>
                </select>
                <button
                  className="btn btn-sm"
                  disabled={busy}
                  data-testid="skeleton-compute"
                  onClick={() => act(() => reviewApi.skeleton(sessionId, scope))}
                >
                  {doc.skeleton.available ? 'Compute again' : 'Compute skeleton'}
                </button>
              </div>
            )}
          </div>

          <div className="panel p-5" data-testid="wall-marks-panel">
            <p className="eyebrow">Wall marks (optional)</p>
            <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
              Measure a rectangle on the wall (tape, or the edges of a painted target), then click
              its corners on a paused frame: bottom-left, bottom-right, top-right, top-left.
              Impacts are then shown in metres along the wall and height above the ground.
            </p>
            {doc.wall.calibrated && (
              <p className="num mt-2 text-[12px]">{doc.wall.fit}</p>
            )}
            {corners === null ? (
              <div className="mt-3 flex flex-wrap gap-2">
                <button className="btn btn-sm" onClick={startMarking} disabled={busy}>
                  {doc.wall.calibrated ? 'Mark again' : 'Mark the corners'}
                </button>
                {doc.wall.calibrated && (
                  <button
                    className="btn btn-ghost btn-sm"
                    disabled={busy}
                    onClick={() => act(() => reviewApi.removeWallMarks(sessionId))}
                  >
                    Remove marks
                  </button>
                )}
              </div>
            ) : (
              <div className="mt-3 text-[12px]">
                <p className="num">
                  {corners.length < 4
                    ? `Click corner ${corners.length + 1} of 4 on the video.`
                    : 'Four corners marked. Now the rectangle’s size:'}
                </p>
                {corners.length === 4 && (
                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    {(['width', 'height', 'bottom'] as const).map((key) => (
                      <label key={key} className="flex items-center gap-1">
                        {key === 'bottom' ? 'bottom above ground' : key}
                        <input
                          className="field num w-[4.5rem]"
                          inputMode="decimal"
                          value={size[key]}
                          onChange={(e) => setSize((s) => ({ ...s, [key]: e.target.value }))}
                        />
                        m
                      </label>
                    ))}
                    <button className="btn btn-sm" disabled={busy} onClick={saveMarks}>
                      Save
                    </button>
                  </div>
                )}
                <button
                  className="btn btn-ghost btn-sm mt-2"
                  onClick={() => {
                    cornersRef.current = null
                    setCorners(null)
                  }}
                >
                  Cancel
                </button>
              </div>
            )}
            {actionError && (
              <p className="mt-2 break-words text-[12px]" style={{ color: 'var(--color-loss)' }}>
                {actionError}
              </p>
            )}
          </div>

          <div className="panel-sunk p-5">
            <p className="eyebrow">Not measured</p>
            <ul className="mt-2 list-disc pl-4 text-[12px] leading-relaxed text-[var(--color-dim)]">
              {doc.not_measured.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </div>
        </div>
      </section>
    </main>
  )
}
