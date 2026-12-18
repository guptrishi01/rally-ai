import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, fetchFrame, reviewerName, setReviewerName, type FrameImage } from '../api'
import type {
  EventLabel,
  LabelMatch,
  LabelSample,
  LabelState,
  PointLabel,
  VisibilityTier,
} from '../types'

/** Why the label file could not be confirmed to be this recording's, if it could not. */
function recordingNote(state: LabelState): string | null {
  return (state as LabelState & { recording_note?: string | null }).recording_note ?? null
}

/**
 * The benchmark labelling tool (`#/label/<staged match>`). A person labels
 * frames and stretches of a tracked match that were sampled to cover it
 * fairly, with the tracker's answer prefilled: labelling is confirming or
 * adjusting, and every label records whether it changed the tracker's.
 *
 * Everything is keyboard-first (the legend is always on screen) because the
 * point is labelling hundreds of these; the custom cursor is not mounted
 * here, since a trailing ring over a 6-pixel ball is the last thing a
 * labeller needs.
 */

const STROKE_KEYS: Record<string, string> = {
  s: 'Serve',
  f: 'Forehand',
  k: 'Backhand',
  v: 'Forehand Volley',
  V: 'Backhand Volley',
  o: 'Overhead',
}

function isTyping(event: KeyboardEvent) {
  const el = event.target as HTMLElement | null
  return !!el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA')
}

function Key({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <span className="mr-3 inline-flex items-center gap-1.5 whitespace-nowrap">
      <kbd className="num rounded-sm border border-[var(--color-line-strong)] bg-[var(--color-paper)] px-1.5 text-[11px]">
        {k}
      </kbd>
      <span>{children}</span>
    </span>
  )
}

/** A frame with click-to-place, the tracker's marker, the label and a loupe. */
function FrameView({
  frame,
  markers,
  onPlace,
}: {
  frame: FrameImage | null
  markers: { x: number; y: number; color: string; label: string; ring?: boolean }[]
  onPlace?: (x: number, y: number) => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<{ x: number; y: number; w: number; h: number } | null>(null)
  if (!frame) {
    return (
      <div className="panel-sunk flex aspect-video w-full items-center justify-center">
        <span className="eyebrow">Decoding frame…</span>
      </div>
    )
  }
  const toSource = (clientX: number, clientY: number) => {
    const box = ref.current!.getBoundingClientRect()
    return {
      x: ((clientX - box.left) / box.width) * frame.sourceWidth,
      y: ((clientY - box.top) / box.height) * frame.sourceHeight,
      w: box.width,
      h: box.height,
      px: clientX - box.left,
      py: clientY - box.top,
    }
  }
  return (
    <div
      ref={ref}
      className="relative w-full select-none overflow-hidden rounded-sm border border-[var(--color-line)]"
      style={{ cursor: onPlace ? 'crosshair' : 'default' }}
      data-testid="label-frame"
      onClick={(e) => {
        if (!onPlace) return
        const p = toSource(e.clientX, e.clientY)
        onPlace(Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10)
      }}
      onMouseMove={(e) => {
        const p = toSource(e.clientX, e.clientY)
        setHover({ x: p.px, y: p.py, w: p.w, h: p.h })
      }}
      onMouseLeave={() => setHover(null)}
    >
      <img src={frame.url} alt={`Frame at ${frame.pts.toFixed(3)} s`} className="block w-full" draggable={false} />
      {markers.map((m) => (
        <span
          key={m.label}
          aria-label={m.label}
          className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full"
          style={{
            left: `${(m.x / frame.sourceWidth) * 100}%`,
            top: `${(m.y / frame.sourceHeight) * 100}%`,
            width: m.ring ? 22 : 9,
            height: m.ring ? 22 : 9,
            border: `2px solid ${m.color}`,
            background: m.ring ? 'transparent' : m.color,
          }}
        />
      ))}
      {hover && onPlace && (
        // A 4x loupe follows the pointer: the far-end ball is a few pixels.
        <div
          className="pointer-events-none absolute hidden rounded-full border-2 border-[var(--color-ink)] sm:block"
          style={{
            width: 150,
            height: 150,
            left: Math.min(hover.x + 20, hover.w - 154),
            top: Math.max(hover.y - 170, 4),
            backgroundImage: `url(${frame.url})`,
            backgroundRepeat: 'no-repeat',
            backgroundSize: `${hover.w * 4}px ${hover.h * 4}px`,
            backgroundPosition: `${-hover.x * 4 + 75}px ${-hover.y * 4 + 75}px`,
          }}
        >
          <span className="absolute left-1/2 top-1/2 h-px w-4 -translate-x-1/2 bg-[var(--color-accent)]" />
          <span className="absolute left-1/2 top-1/2 h-4 w-px -translate-y-1/2 bg-[var(--color-accent)]" />
        </div>
      )}
    </div>
  )
}

function useFrame(file: string, t: number | null) {
  const [frame, setFrame] = useState<FrameImage | null>(null)
  const [error, setError] = useState<string | null>(null)
  const current = useRef<FrameImage | null>(null)
  const go = useCallback(
    (at: number, step = 0) =>
      fetchFrame(file, at, step, 1280)
        .then((next) => {
          if (current.current) URL.revokeObjectURL(current.current.url)
          current.current = next
          setFrame(next)
          setError(null)
        })
        .catch((err) => {
          setError(err instanceof Error ? err.message : 'Could not decode the frame.')
        }),
    [file],
  )
  useEffect(() => {
    if (t != null) go(t)
  }, [t, go])
  return { frame, error, go }
}

// The labeller's finer reading of a ball frame (`benchmark.VISIBILITY_TIERS`).
// Each tier implies the coarse `visibility` the benchmark scores on.
const TIER_VISIBILITY: Record<VisibilityTier, 'visible' | 'not_visible'> = {
  visible: 'visible',
  partly_hidden: 'visible',
  hidden: 'not_visible',
  absent: 'not_visible',
}
const TIER_NAMES: Record<VisibilityTier, string> = {
  visible: 'visible',
  partly_hidden: 'partly hidden',
  hidden: 'hidden',
  absent: 'no ball',
}
const TIERS: [VisibilityTier, string, string][] = [
  ['visible', 'Visible', '1'],
  ['partly_hidden', 'Partly hidden', '2'],
  ['hidden', 'Hidden', '3'],
  ['absent', 'No ball', 'N'],
]

/** Where a sample's saved label put the ball, if it saw one. */
function placeOf(sample: LabelSample | undefined): { x: number; y: number } | null {
  const label = sample?.label
  return label?.visibility === 'visible' && label.x != null ? { x: label.x, y: label.y! } : null
}

function BallPanel({
  file,
  samples,
  onSaved,
  blind = false,
}: {
  file: string
  samples: LabelSample[]
  onSaved: () => Promise<void>
  /** A blind task: no tracker answer, no stratum - only the frame. */
  blind?: boolean
}) {
  const firstOpen = Math.max(0, samples.findIndex((s) => !s.label))
  const [index, setIndex] = useState(firstOpen)
  const sample = samples[index]
  const { frame, error, go } = useFrame(file, sample?.pts ?? null)
  const [place, setPlace] = useState(() => placeOf(sample))
  const [uncertain, setUncertain] = useState(() => !!sample?.label?.uncertain)
  const [tier, setTier] = useState<VisibilityTier>(() => sample?.label?.visibility_tier ?? 'visible')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  // Another sample (or the same one reloaded): start from its saved label.
  const [shownSample, setShownSample] = useState(sample)
  if (sample !== shownSample) {
    setShownSample(sample)
    setPlace(placeOf(sample))
    setUncertain(!!sample?.label?.uncertain)
    setTier(sample?.label?.visibility_tier ?? 'visible')
  }

  const prefill = sample?.prefill.ball
  const onTrackerFrame = frame && prefill && Math.abs(frame.pts - prefill.pts) < 0.004

  const save = useCallback(
    async (chosen: VisibilityTier) => {
      if (!sample || !frame) return
      const visibility = TIER_VISIBILITY[chosen]
      setTier(chosen)
      const at =
        place ??
        (onTrackerFrame && prefill?.x != null ? { x: prefill.x, y: prefill.y! } : null)
      if (visibility === 'visible' && !at) {
        setMessage('Click the ball first (or press 3 if it is hidden, N if there is no ball).')
        return
      }
      setBusy(true)
      try {
        await api.saveBall(file, {
          sample: sample.id,
          visibility,
          visibility_tier: chosen,
          x: at?.x,
          y: at?.y,
          pts: frame.pts,
          frame: frame.index,
          uncertain,
        })
        setMessage(null)
        await onSaved()
        const next = samples.findIndex((s, k) => k > index && !s.label)
        setIndex(next === -1 ? Math.min(index + 1, samples.length - 1) : next)
      } catch (err) {
        setMessage(err instanceof Error ? err.message : 'Could not save.')
      } finally {
        setBusy(false)
      }
    },
    [sample, frame, place, onTrackerFrame, prefill, file, uncertain, onSaved, samples, index],
  )

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (isTyping(event) || busy || !frame) return
      const step = event.shiftKey ? 10 : 1
      if (event.key === 'ArrowRight') go(frame.pts, step)
      else if (event.key === 'ArrowLeft') go(frame.pts, -step)
      else if (event.key === 'Enter') save(TIER_VISIBILITY[tier] === 'visible' ? tier : 'visible')
      else if (event.key === '1') setTier('visible')
      else if (event.key === '2') setTier('partly_hidden')
      else if (event.key === '3') save('hidden')
      else if (event.key === 'n' || event.key === 'N') save('absent')
      else if (event.key === 'u' || event.key === 'U') setUncertain((u) => !u)
      else if (event.key === 'c' || event.key === 'C') setPlace(null)
      else if (event.key === ']') setIndex((i) => Math.min(i + 1, samples.length - 1))
      else if (event.key === '[') setIndex((i) => Math.max(i - 1, 0))
      else return
      event.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, frame, go, save, samples.length, tier])

  if (!sample) return <p className="lede">No ball frames were sampled.</p>
  const markers = []
  if (onTrackerFrame && prefill?.x != null)
    markers.push({ x: prefill.x, y: prefill.y!, color: 'var(--color-data, #2E5FA8)', label: 'tracker', ring: true })
  if (place) markers.push({ x: place.x, y: place.y, color: 'var(--color-accent)', label: 'your label' })
  const done = samples.filter((s) => s.label).length

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_17rem]">
      <div>
        <FrameView frame={frame} markers={markers} onPlace={(x, y) => setPlace({ x, y })} />
        {error && (
          <p className="mt-2 text-[13px]" style={{ color: 'var(--color-loss)' }}>
            {error}
          </p>
        )}
        <p className="mt-3 text-[12px] leading-loose text-[var(--color-dim)]">
          <Key k="click">place the ball</Key>
          <Key k="Enter">{blind ? 'save your click' : <>save (the tracker&rsquo;s ring if you did not click)</>}</Key>
          <Key k="1 / 2">visible / partly hidden (then Enter)</Key>
          <Key k="3">hidden - there, but cannot be placed (not visible)</Key>
          <Key k="N">no ball in play (not visible)</Key>
          <Key k="U">unsure</Key>
          <Key k="← →">frame (Shift: 10)</Key>
          <Key k="C">clear click</Key>
          <Key k="[ ]">previous / next sample</Key>
        </p>
      </div>
      <aside className="text-[13px]" data-testid="ball-sidebar">
        <p className="eyebrow">
          Ball frame {index + 1} / {samples.length} · {done} labelled
        </p>
        <p className="num mt-3">
          {frame ? `${frame.pts.toFixed(3)} s · frame ${frame.index}${frame.exact ? '' : ' (approx.)'}` : '…'}
        </p>
        {blind ? (
          <p className="mt-2 text-[var(--color-dim)]" data-testid="blind-note">
            Blind task: no model&rsquo;s answer is shown. Click the centre of this court&rsquo;s
            match ball wherever you can see it - in the air, bouncing, or in a hand - and press
            Enter; press 2 first if part of it is covered. If it is there but you cannot place it
            (behind a player or the net tape) press 3; if no ball is in play or it is out of shot,
            press N. Press U as well if you are guessing.
          </p>
        ) : (
          <>
            <p className="mt-2 text-[var(--color-dim)]">
              {Object.entries(sample.stratum)
                .map(([k, v]) => `${k}: ${v}`)
                .join(' · ')}
            </p>
            <p className="mt-3">
              Tracker:{' '}
              {!prefill || prefill.state === 'none'
                ? 'no ball'
                : `${prefill.state} at ${prefill.x?.toFixed(0)}, ${prefill.y?.toFixed(0)} (conf ${prefill.confidence?.toFixed(2)})`}
              {prefill && !onTrackerFrame && frame ? ' - on another frame' : ''}
            </p>
          </>
        )}
        <p className="mt-2">
          Yours: {place ? `${place.x.toFixed(0)}, ${place.y.toFixed(0)}` : '—'}
          {uncertain && <span className="eyebrow ml-2" style={{ color: 'var(--color-accent)' }}>unsure</span>}
        </p>
        <div className="mt-3" data-testid="tier-control">
          <p className="eyebrow">Visibility</p>
          <div className="mt-2 flex flex-wrap gap-1" role="radiogroup" aria-label="Ball visibility">
            {TIERS.map(([value, name, key]) => (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={tier === value}
                data-tier={value}
                className={`btn btn-sm ${tier === value ? '' : 'btn-ghost'}`}
                disabled={busy}
                onClick={() => (TIER_VISIBILITY[value] === 'visible' ? setTier(value) : save(value))}
              >
                {name} <kbd className="ml-1">{key}</kbd>
              </button>
            ))}
          </div>
        </div>
        {sample.label && (
          <p className="mt-2 text-[var(--color-dim)]" data-testid="saved-tier">
            Saved: {sample.label.visibility_tier ? TIER_NAMES[sample.label.visibility_tier] : sample.label.visibility}
            {blind ? '' : sample.label.changed ? ' (changed the tracker)' : ' (confirmed)'}
          </p>
        )}
        <div className="mt-4 flex flex-wrap gap-2">
          <button
            className="btn btn-sm"
            disabled={busy}
            onClick={() => save(TIER_VISIBILITY[tier] === 'visible' ? tier : 'visible')}
          >
            Save
          </button>
        </div>
        {message && <p className="mt-3" style={{ color: 'var(--color-loss)' }}>{message}</p>}
      </aside>
    </div>
  )
}

function eventsFor(sample: LabelSample): EventLabel[] {
  if (sample.label?.events?.length) return sample.label.events.map((e) => ({ ...e }))
  return (sample.prefill.events ?? []).map((e, k) => ({ ...e, real: true, prefill_index: k }))
}

function pointFor(sample: LabelSample): PointLabel {
  const saved = sample.label?.point
  if (saved) return { ...saved }
  const p = sample.prefill.point
  if (p) return { real: true, start: p.start, end: p.end, server: p.server, side: p.side, host_won: p.host_won, attempts: p.attempts }
  return { real: sample.kind !== 'gap' }
}

function WindowPanel({
  file,
  state,
  samples,
  onSaved,
}: {
  file: string
  state: LabelState
  samples: LabelSample[]
  onSaved: () => Promise<void>
}) {
  const firstOpen = Math.max(0, samples.findIndex((s) => !s.label))
  const [index, setIndex] = useState(firstOpen)
  const sample = samples[index]
  const [events, setEvents] = useState<EventLabel[]>(() => (sample ? eventsFor(sample) : []))
  const [point, setPoint] = useState<PointLabel>(() => (sample ? pointFor(sample) : { real: true }))
  const [current, setCurrent] = useState(0)
  const [complete, setComplete] = useState(() => sample?.label?.window?.complete ?? true)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const start = sample?.start ?? null
  const { frame, error, go } = useFrame(file, start)

  // Another window (or the same one reloaded, or another match): start from
  // its saved labels, else the tracker's.
  const [shown, setShown] = useState({ sample, file })
  if (sample !== shown.sample || file !== shown.file) {
    setShown({ sample, file })
    if (sample) {
      setEvents(eventsFor(sample))
      setPoint(pointFor(sample))
      setCurrent(0)
      setComplete(sample.label?.window?.complete ?? true)
    }
  }
  // ...and show the frame of its first event.
  useEffect(() => {
    if (!sample) return
    const first = eventsFor(sample)[0]
    if (first) go(first.pts)
  }, [sample, go])

  const event = events[current]
  const patch = useCallback(
    (change: Partial<EventLabel>) =>
      setEvents((prev) => prev.map((e, k) => (k === current ? { ...e, ...change } : e))),
    [current],
  )
  const select = useCallback(
    (k: number) => {
      if (!events[k]) return
      setCurrent(k)
      go(events[k].pts)
    },
    [events, go],
  )

  const save = useCallback(async () => {
    if (!sample) return
    setBusy(true)
    try {
      await api.saveWindow(file, {
        sample: sample.id,
        complete,
        point,
        events: events.map((e) => ({
          kind: e.kind,
          pts: e.pts,
          frame: e.frame ?? null,
          hitter: e.hitter ?? null,
          stroke: e.stroke ?? null,
          result: e.result ?? null,
          real: e.real !== false,
          really: e.real === false ? (e.really ?? 'none') : null,
          uncertain: !!e.uncertain,
          tracker_ref: e.tracker_ref,
          prefill_index: e.tracker_ref ? undefined : e.prefill_index,
        })),
      })
      setMessage(null)
      await onSaved()
      const next = samples.findIndex((s, k) => k > index && !s.label)
      setIndex(next === -1 ? Math.min(index + 1, samples.length - 1) : next)
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'Could not save.')
    } finally {
      setBusy(false)
    }
  }, [sample, file, complete, point, events, onSaved, samples, index])

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (isTyping(e) || busy || !frame) return
      const step = e.shiftKey ? 10 : 1
      const key = e.key
      if (key === 'ArrowRight' || key === 'ArrowLeft') {
        const delta = key === 'ArrowRight' ? step : -step
        fetchFrame(file, frame.pts, delta, 1280).then((f) => {
          go(f.pts)
          if (event) patch({ pts: f.pts, frame: f.index })
        })
      } else if (key === 'ArrowDown') select(Math.min(current + 1, events.length - 1))
      else if (key === 'ArrowUp') select(Math.max(current - 1, 0))
      else if (key === 'a' || key === 'A') {
        const added: EventLabel = { kind: 'hit', pts: frame.pts, frame: frame.index, real: true, hitter: null }
        const next = [...events, added].sort((x, y) => x.pts - y.pts)
        setEvents(next)
        setCurrent(next.indexOf(added))
      } else if (!event) return
      else if (key === 'h') patch({ kind: 'hit' })
      else if (key === 'b') patch({ kind: 'bounce', hitter: null, stroke: null })
      else if (key === 'n') patch({ kind: 'net', hitter: null, stroke: null, result: null })
      else if (key === '1') patch({ hitter: 'host' })
      else if (key === '2') patch({ hitter: 'guest' })
      else if (key in STROKE_KEYS) patch({ stroke: STROKE_KEYS[key] })
      else if (key === 'i') patch({ result: 'in' })
      else if (key === 'x') patch({ result: 'out' })
      else if (key === 't') patch({ result: 'net' })
      else if (key === 'u') patch({ uncertain: !event.uncertain })
      else if (key === 'Delete' || key === 'Backspace')
        patch({ real: event.real === false, really: event.real === false ? null : 'none' })
      else if (key === 'B' && event.real === false) patch({ really: 'bounce' })
      else if (key === 'q') setPoint((p) => ({ ...p, start: frame.pts }))
      else if (key === 'e') setPoint((p) => ({ ...p, end: frame.pts }))
      else if (key === 'Enter') save()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, frame, file, go, event, patch, select, current, events, save])

  if (!sample) return <p className="lede">No windows were sampled.</p>
  const host = state.host_name ?? 'host'
  const guest = state.guest_name ?? 'guest'
  const done = samples.filter((s) => s.label).length
  const choice = (on: boolean) => ({
    borderColor: on ? 'var(--color-accent)' : 'var(--color-line-strong)',
    color: on ? 'var(--color-accent)' : 'var(--color-dim)',
  })

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_21rem]">
      <div>
        <FrameView frame={frame} markers={[]} />
        {error && <p className="mt-2 text-[13px]" style={{ color: 'var(--color-loss)' }}>{error}</p>}
        <p className="mt-3 text-[12px] leading-loose text-[var(--color-dim)]">
          <Key k="↑ ↓">event</Key>
          <Key k="← →">move it a frame (Shift: 10)</Key>
          <Key k="A">add event here</Key>
          <Key k="H B N">hit / bounce / net</Key>
          <Key k="1 2">hitter you / opponent</Key>
          <Key k="S F K V ⇧V O">serve, fore, back, volley, back volley, overhead</Key>
          <Key k="I X T">in / out / net</Key>
          <Key k="Del">not real (⇧B: was a bounce)</Key>
          <Key k="U">unsure</Key>
          <Key k="Q E">point starts / ends here</Key>
          <Key k="Enter">save window</Key>
        </p>
      </div>
      <aside className="text-[13px]" data-testid="window-sidebar">
        <p className="eyebrow">
          {sample.kind === 'gap' ? 'Gap' : 'Rally'} window {index + 1} / {samples.length} · {done} labelled
        </p>
        <p className="num mt-2">
          {sample.start?.toFixed(2)}–{sample.end?.toFixed(2)} s
          {frame ? ` · now ${frame.pts.toFixed(3)} s (frame ${frame.index})` : ''}
        </p>
        <p className="mt-1 text-[var(--color-dim)]">
          {Object.entries(sample.stratum).map(([k, v]) => `${k}: ${v}`).join(' · ')}
        </p>
        <ol className="mt-3 max-h-64 space-y-1 overflow-y-auto pr-1" data-testid="event-list">
          {events.map((e, k) => (
            <li key={k}>
              <button
                className="num w-full rounded-sm px-2 py-1 text-left text-[12px]"
                style={{
                  background: k === current ? 'color-mix(in srgb, var(--color-accent) 12%, transparent)' : 'transparent',
                  textDecoration: e.real === false ? 'line-through' : 'none',
                }}
                onClick={() => select(k)}
              >
                {e.pts.toFixed(3)} {e.kind}
                {e.kind === 'hit' && ` · ${e.hitter === 'host' ? host : e.hitter === 'guest' ? guest : '?'}`}
                {e.stroke ? ` · ${e.stroke}` : ''}
                {e.result ? ` · ${e.result}` : ''}
                {e.uncertain ? ' · unsure' : ''}
                {e.real === false ? ` (${e.really === 'bounce' ? 'was a bounce' : 'not real'})` : ''}
                {e.prefill_index == null && !e.tracker_ref ? ' · added' : ''}
              </button>
            </li>
          ))}
          {!events.length && <li className="text-[var(--color-dim)]">No events: press A at each one you see.</li>}
        </ol>

        <div className="mt-4 border-t border-[var(--color-line)] pt-3">
          <p className="eyebrow">The point</p>
          <label className="mt-2 flex items-center gap-2">
            <input type="checkbox" checked={point.real} onChange={(e) => setPoint({ ...point, real: e.target.checked })} />
            A real point is played here
          </label>
          {point.real && (
            <div className="mt-2 space-y-2">
              <p className="num text-[12px]">
                serve {point.start?.toFixed(3) ?? '—'} → last shot {point.end?.toFixed(3) ?? '—'} (Q / E)
              </p>
              {(
                [
                  ['server', [['host', host], ['guest', guest]]],
                  ['side', [['deuce', 'deuce'], ['ad', 'ad']]],
                  ['host_won', [[true, `${host} won`], [false, `${guest} won`], [null, 'unsure']]],
                ] as const
              ).map(([field, options]) => (
                <div key={field} className="flex flex-wrap gap-1.5">
                  {options.map(([value, text]) => (
                    <button
                      key={String(value)}
                      className="rounded-full border px-2.5 py-0.5 text-[12px]"
                      style={choice((point as unknown as Record<string, unknown>)[field] === value)}
                      onClick={() => setPoint({ ...point, [field]: value })}
                    >
                      {text}
                    </button>
                  ))}
                </div>
              ))}
              <label className="flex items-center gap-2 text-[12px]">
                serve attempts
                <input
                  className="field num !w-16 !py-0.5 !text-[12px]"
                  type="number"
                  min={1}
                  max={3}
                  value={point.attempts ?? ''}
                  onChange={(e) => setPoint({ ...point, attempts: e.target.value ? Number(e.target.value) : null })}
                />
              </label>
            </div>
          )}
          <label className="mt-3 flex items-center gap-2">
            <input type="checkbox" checked={complete} onChange={(e) => setComplete(e.target.checked)} />
            Every event in this window is labelled
          </label>
        </div>
        <button className="btn btn-sm mt-4" disabled={busy} onClick={save}>
          {busy ? 'Saving…' : 'Save window'}
        </button>
        {message && <p className="mt-3" style={{ color: 'var(--color-loss)' }}>{message}</p>}
      </aside>
    </div>
  )
}

export default function LabelTool({ file }: { file: string | null }) {
  const [matches, setMatches] = useState<LabelMatch[] | null>(null)
  const [state, setState] = useState<LabelState | null>(null)
  const [mode, setMode] = useState<'ball' | 'window' | 'report'>('ball')
  const [report, setReport] = useState<string[] | null>(null)
  const [split, setSplit] = useState('test')
  const [name, setName] = useState(reviewerName())
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback((): Promise<void> => {
    if (!file) return Promise.resolve()
    return api
      .labelState(file)
      .then((fresh) => setState(fresh))
      .catch((err) => {
        setError(err instanceof Error ? err.message : 'Could not load the labels.')
      })
  }, [file])

  useEffect(() => {
    if (file) refresh()
    else api.labelMatches().then(setMatches).catch((err) => setError(String(err)))
  }, [file, refresh])

  useEffect(() => {
    if (mode === 'report' && file) api.labelReport(file).then((r) => setReport(r.lines)).catch((e) => setReport([String(e)]))
  }, [mode, file, state])

  const ball = useMemo(() => state?.samples.filter((s) => s.kind === 'ball_frame') ?? [], [state])
  const windows = useMemo(() => state?.samples.filter((s) => s.kind !== 'ball_frame') ?? [], [state])

  return (
    <div className="min-h-screen bg-[var(--color-paper)]">
      <header className="border-b border-[var(--color-line)]">
        <div className="wrap flex flex-wrap items-center justify-between gap-4 py-4">
          <a href="#/" className="text-[17px]" style={{ fontFamily: 'var(--font-serif)', fontWeight: 500 }}>
            Rally AI <span className="eyebrow ml-2">benchmark labelling</span>
          </a>
          <label className="flex items-center gap-2 text-[12px]">
            <span className="eyebrow">Labeller</span>
            <input
              className="field !w-36 !py-1 !text-[13px]"
              value={name}
              placeholder="your name"
              onChange={(e) => {
                setName(e.target.value)
                setReviewerName(e.target.value)
              }}
            />
          </label>
        </div>
      </header>
      <main className="wrap py-6">
        {error && <p className="mb-4 text-[13px]" style={{ color: 'var(--color-loss)' }}>{error}</p>}
        {!file && (
          <div data-testid="label-matches">
            <h1 className="h2">Label a tracked match</h1>
            <p className="lede mt-3 text-[15px]">
              Frames and stretches are sampled across the whole match - far end and near, serves
              and rallies, where the tracker was sure and where it was not - with its answers
              prefilled. Labels are saved outside the repository.
            </p>
            <ul className="mt-6 space-y-2">
              {(matches ?? []).map((m) => (
                <li key={m.json_filename}>
                  <a className="link" href={`#/label/${encodeURIComponent(m.json_filename)}`}>
                    {m.date} · {m.opponent}
                  </a>{' '}
                  <span className="text-[12px] text-[var(--color-dim)]">
                    {m.started ? `${m.split} split, started` : 'not started'}
                  </span>
                </li>
              ))}
              {matches && !matches.length && <li className="text-[var(--color-dim)]">No match tracked from video is staged.</li>}
            </ul>
          </div>
        )}
        {file && state && !state.samples.length && (
          <div className="panel max-w-xl p-6" data-testid="label-start">
            <h1 className="h3">Start labelling this match</h1>
            <p className="mt-3 text-[14px] leading-relaxed">
              The match joins one split for good - a match never moves between splits, so the
              benchmark cannot leak into training.
            </p>
            {!state.video.available && (
              <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>{state.video.reason}</p>
            )}
            <div className="mt-4 flex items-center gap-3">
              <select className="field !w-32" value={split} onChange={(e) => setSplit(e.target.value)}>
                <option value="test">test</option>
                <option value="val">val</option>
                <option value="train">train</option>
              </select>
              <button
                className="btn"
                data-testid="label-sample"
                onClick={async () => {
                  try {
                    setState(await api.startLabelling(file, split))
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Could not start.')
                  }
                }}
              >
                Sample the match
              </button>
            </div>
          </div>
        )}
        {file && state && state.samples.length > 0 && (
          <>
            <div className="mb-5 flex flex-wrap items-center gap-2" role="tablist">
              {(
                [
                  ['ball', `Ball frames (${ball.filter((s) => s.label).length}/${ball.length})`],
                  ['window', `Events & points (${windows.filter((s) => s.label).length}/${windows.length})`],
                  ['report', 'Score the tracker'],
                ] as const
              )
                // A blind task is scored offline afterwards, and has no windows.
                .filter(([id]) => !state.blind || (id === 'ball' || (id === 'window' && windows.length > 0)))
                .map(([id, text]) => (
                <button
                  key={id}
                  role="tab"
                  aria-selected={mode === id}
                  className={mode === id ? 'btn btn-sm' : 'btn btn-ghost btn-sm'}
                  onClick={() => setMode(id)}
                >
                  {text}
                </button>
              ))}
              <span className="eyebrow ml-auto break-all" title={state.label_file}>
                {state.split} split · {state.label_file.split(/[\\/]/).pop()}
              </span>
            </div>
            {!state.video.available && (
              <p className="mb-4 text-[13px]" style={{ color: 'var(--color-loss)' }}>{state.video.reason}</p>
            )}
            {/* The label file could not be confirmed to be this recording's (no SHA-256). */}
            {recordingNote(state) && (
              <p className="mb-4 text-[13px]" style={{ color: 'var(--color-loss)' }} data-testid="recording-note">
                {recordingNote(state)}
              </p>
            )}
            {mode === 'ball' && <BallPanel file={file} samples={ball} onSaved={refresh} blind={!!state.blind} />}
            {mode === 'window' && <WindowPanel file={file} state={state} samples={windows} onSaved={refresh} />}
            {mode === 'report' && !state.blind && (
              <pre className="panel-sunk overflow-x-auto p-4 text-[12px] leading-relaxed" data-testid="label-report">
                {(report ?? ['Scoring…']).join('\n')}
              </pre>
            )}
          </>
        )}
      </main>
    </div>
  )
}
