import { useMemo, useState } from 'react'
import { Court } from '../components/PlacementCourt'
import { HALF_DOUBLES, NET, VIEW_H, VIEW_W, sx, sy } from '../components/courtGeometry'
import { lastAtOrBefore, STROKE_SHAPES } from '../practice/reviewMath'
import type { MatchReviewDocument, StrokeGroup } from './matchReviewApi'
import { STROKE_GROUPS } from './matchReviewApi'

/**
 * Where shots landed, filling in as the video plays: each landing appears
 * when the shot that produced it is hit, where it fell (the camera's end at
 * the bottom). Shape is the stroke, colour the hitter, and the line the one
 * provenance rule: filled measured, dashed interpolated, dotted inferred,
 * grey "?" unknown. A landing estimated from the ball's flight is its own
 * symbol - a dotted ring with a cross - and never looks like a seen bounce.
 */

const HOST = '#1d66bf'
const GUEST = '#0b1533'
const GREY = '#9aa0ae'
const SHAPES: Record<StrokeGroup, string> = { ...STROKE_SHAPES, serve: 'cross' } as Record<
  StrokeGroup,
  string
>

type Who = 'both' | 'host' | 'guest'

interface Mark {
  index: number
  /** Position in time order among all landings. */
  order: number
  t: number
  x: number
  y: number
  estimated: boolean
  group: StrokeGroup
  host: boolean | null
  provenance: string | null
  label: string
}

function dash(provenance: string | null): string | undefined {
  if (provenance === 'interpolated') return '4 3'
  if (provenance === 'inferred') return '1.5 2.5'
  return undefined
}

function Shape({ m, r, recent }: { m: Mark; r: number; recent: boolean }) {
  const unknown = m.host === null || m.group === 'unknown' || m.provenance === null
  const colour = unknown ? GREY : m.host ? HOST : GUEST
  const cx = sx(m.x)
  const cy = sy(m.y)
  const size = recent ? r * 1.6 : r
  if (m.estimated) {
    return (
      <g data-mark="estimated">
        <title>{m.label}</title>
        <circle cx={cx} cy={cy} r={size} fill="none" stroke={colour} strokeWidth={1.6} strokeDasharray="1.5 2.5" />
        <path
          d={`M${cx - size * 0.6} ${cy - size * 0.6}L${cx + size * 0.6} ${cy + size * 0.6}M${cx - size * 0.6} ${cy + size * 0.6}L${cx + size * 0.6} ${cy - size * 0.6}`}
          stroke={colour}
          strokeWidth={1.2}
        />
      </g>
    )
  }
  const filled = m.provenance === 'measured' && !unknown
  const common = {
    fill: filled ? colour : 'var(--color-paper-3)',
    stroke: colour,
    strokeWidth: 1.6,
    strokeDasharray: dash(m.provenance),
  }
  const shape = SHAPES[m.group]
  let body
  if (shape === 'square') body = <rect x={cx - size * 0.85} y={cy - size * 0.85} width={size * 1.7} height={size * 1.7} {...common} />
  else if (shape === 'triangle')
    body = <path d={`M${cx} ${cy - size * 1.1}L${cx + size} ${cy + size * 0.8}L${cx - size} ${cy + size * 0.8}Z`} {...common} />
  else if (shape === 'diamond')
    body = <path d={`M${cx} ${cy - size * 1.2}L${cx + size * 1.2} ${cy}L${cx} ${cy + size * 1.2}L${cx - size * 1.2} ${cy}Z`} {...common} />
  else if (shape === 'cross')
    body = (
      <path
        d={`M${cx - size} ${cy}H${cx + size}M${cx} ${cy - size}V${cy + size}`}
        {...common}
        strokeWidth={filled ? 2.6 : 1.6}
        fill="none"
      />
    )
  else body = <circle cx={cx} cy={cy} r={size} {...common} />
  return (
    <g data-mark={m.provenance ?? 'unknown'}>
      <title>{m.label}</title>
      {body}
      {unknown && (
        <text x={cx} y={cy + size * 0.45} textAnchor="middle" fontSize={size * 1.3} fill={GREY}>
          ?
        </text>
      )}
    </g>
  )
}

export default function CourtMap({ doc, t }: { doc: MatchReviewDocument; t: number }) {
  const [who, setWho] = useState<Who>('both')
  const [estimates, setEstimates] = useState(true)
  const s = doc.shots
  const { host, guest } = doc.players

  // Every landing in a point, in time order (corrected shots can be out of order).
  const all = useMemo(() => {
    const marks: Mark[] = []
    for (let i = 0; i < s.id.length; i++) {
      const at = s.t[i]
      const where = s.bounce[i] ?? s.landing[i]
      if (s.point[i] < 0 || at === null || !where) continue
      const estimated = !s.bounce[i]
      const hitter = s.host[i] === null ? 'hitter unknown' : s.host[i] ? host : guest
      const stroke = s.stroke[i] && s.stroke[i] !== 'Unclear' ? s.stroke[i] : 'stroke unknown'
      marks.push({
        index: i,
        order: 0,
        t: at,
        x: where[0],
        y: where[1],
        estimated,
        group: s.stroke_group[i],
        host: s.host[i],
        provenance: estimated ? 'inferred' : s.bounce_provenance[i],
        label: `${hitter} · ${stroke} · ${
          estimated
            ? 'landing estimated from the ball’s flight (inferred), not seen'
            : `bounce ${s.bounce_provenance[i] ?? 'of unknown origin'}`
        } · ${s.result[i] ?? 'result unknown'}`,
      })
    }
    marks.sort((a, b) => a.t - b.t)
    marks.forEach((m, i) => (m.order = i))
    return marks
  }, [s, host, guest])
  const times = useMemo(() => all.map((m) => m.t), [all])
  const shownCount = lastAtOrBefore(times, t) + 1
  const shown = useMemo(
    () =>
      all
        .slice(0, shownCount)
        .filter((m) => (who === 'both' ? true : who === 'host' ? m.host === true : m.host === false))
        .filter((m) => estimates || !m.estimated),
    [all, shownCount, who, estimates],
  )
  // Marks older than 1.5 s only change when a shot is hit, so they are drawn
  // once per shot rather than on every tick of the clock.
  const settledCount = lastAtOrBefore(times, t - 1.5) + 1
  const settled = useMemo(
    () =>
      shown
        .filter((m) => m.order < settledCount)
        .map((m) => <Shape key={m.index} m={m} r={5} recent={false} />),
    [shown, settledCount],
  )
  const recent = shown.filter((m) => m.order >= settledCount)
  const seen = shown.filter((m) => !m.estimated).length
  const counts: Record<string, number> = {}
  for (const m of shown) counts[m.group] = (counts[m.group] ?? 0) + 1

  return (
    <div data-testid="court-map">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <p className="eyebrow">Where shots landed &middot; court metres</p>
        <div className="flex flex-wrap gap-2 text-[12px]" role="group" aria-label="Whose shots">
          {(
            [
              ['both', 'Both'],
              ['host', host],
              ['guest', guest],
            ] as const
          ).map(([v, text]) => (
            <button
              key={v}
              className={`btn btn-sm ${who === v ? '' : 'btn-ghost'}`}
              aria-pressed={who === v}
              onClick={() => setWho(v)}
            >
              {text}
            </button>
          ))}
          <button
            className={`btn btn-sm ${estimates ? '' : 'btn-ghost'}`}
            aria-pressed={estimates}
            onClick={() => setEstimates(!estimates)}
          >
            Estimated landings
          </button>
        </div>
      </div>
      <svg
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        className="mx-auto mt-3 block max-h-[70vh] w-full max-w-[420px]"
        role="img"
        aria-label={`${shown.length} landings so far`}
        data-testid="court-svg"
        data-seen={seen}
        data-estimated={shown.length - seen}
      >
        <rect width={VIEW_W} height={VIEW_H} fill="var(--color-paper-2)" />
        <Court />
        <text x={sx(0)} y={sy(-1.6)} textAnchor="middle" className="placement-label">
          camera end
        </text>
        <text x={sx(HALF_DOUBLES + 0.25)} y={sy(NET) - 5} textAnchor="end" className="placement-label">
          net
        </text>
        {settled}
        {recent.map((m) => (
          <Shape key={m.index} m={m} r={5} recent />
        ))}
      </svg>
      <p className="num mt-2 text-[12px]" data-testid="court-count">
        {seen} seen bounce{seen === 1 ? '' : 's'} and {shown.length - seen} estimated landing
        {shown.length - seen === 1 ? '' : 's'} so far &middot; of {doc.counts.seen_bounces} seen
        and {doc.counts.estimated_landings} estimated in the match; {doc.counts.shots} shots in
        points, the rest landed unseen
      </p>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[12px]" aria-label="Landings shown, by stroke">
        <li className="text-[var(--color-dim)]">Landings shown, by stroke:</li>
        {STROKE_GROUPS.map((g) => (
          <li key={g} className="num">
            {g} {counts[g] ?? 0}
          </li>
        ))}
      </ul>
      <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
        Shape: serve cross, forehand circle, backhand square, volley triangle, overhead diamond,
        unknown grey ring with &ldquo;?&rdquo;. Colour: blue {host}, dark {guest}. Filled: the bounce
        was measured; dashed: interpolated; dotted: inferred. A dotted ring with a cross is a
        landing <strong>estimated from the ball&apos;s flight</strong> (inferred, physics-v1) where
        no bounce was seen - never a seen bounce. A landing appears as its shot is hit.
      </p>
    </div>
  )
}
