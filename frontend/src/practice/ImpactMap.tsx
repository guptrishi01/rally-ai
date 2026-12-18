import { useEffect, useRef, useState } from 'react'
import type { ReviewDocument } from './reviewApi'
import { BLUE, mark } from './reviewDraw'
import { density, lastAtOrBefore } from './reviewMath'

/**
 * Where the ball struck the wall, built up as the video plays: each impact
 * appears at its own moment, shaped by the stroke that produced it, or as a
 * density. In image pixels (over a still of the recording) unless wall
 * marks put it in metres on the wall. Only impacts the tracker staged with a
 * position are drawn; the counts say how many rebounds had none.
 */

const GROUPS = ['forehand', 'backhand', 'volley', 'overhead', 'unknown', 'no hit'] as const
const MIN_FOR_DENSITY = 5

interface Props {
  doc: ReviewDocument
  t: number
  still: HTMLCanvasElement | null
}

export default function ImpactMap({ doc, t, still }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [view, setView] = useState<'points' | 'density'>('points')
  const shown = lastAtOrBefore(doc.impacts.t, t) + 1
  const metres = doc.wall.space === 'metres'

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const width = canvas.width
    const height = canvas.height
    ctx.clearRect(0, 0, width, height)
    const frame = doc.frame_size ?? [1280, 720]
    // Image space: processed pixels over a still. Metres: the wall, ground at the bottom.
    let toCanvas: (p: [number, number]) => [number, number]
    let spread: number
    const points: [number, number][] = []
    if (metres) {
      const placed = doc.impacts.wall_m.filter((m): m is [number, number] => m !== null)
      const rect = doc.wall.rectangle_m ?? []
      const xs = [0, ...rect.map((p) => p[0]), ...placed.map((p) => p[0])]
      const hs = [0, ...rect.map((p) => p[1]), ...placed.map((p) => p[1])]
      const x0 = Math.min(...xs) - 0.5
      const x1 = Math.max(...xs) + 0.5
      const h1 = Math.max(...hs) + 0.5
      const k = Math.min((width - 60) / (x1 - x0), (height - 40) / h1)
      toCanvas = (p) => [40 + (p[0] - x0) * k, height - 24 - p[1] * k]
      spread = 0.25 * k
      ctx.fillStyle = '#efeadd'
      ctx.fillRect(0, 0, width, height)
      ctx.strokeStyle = '#5a5f72'
      ctx.lineWidth = 1
      ctx.beginPath()
      const [gx0, gy] = toCanvas([x0, 0])
      const [gx1] = toCanvas([x1, 0])
      ctx.moveTo(gx0, gy)
      ctx.lineTo(gx1, gy)
      ctx.stroke()
      ctx.fillStyle = '#5a5f72'
      ctx.font = '11px Geist Mono, monospace'
      for (let h = 0; h <= h1; h += 0.5) {
        const [, y] = toCanvas([x0, h])
        ctx.fillText(`${h.toFixed(1)} m`, 2, y + 4)
      }
      if (rect.length === 4) {
        ctx.setLineDash([4, 3])
        ctx.beginPath()
        rect.forEach((p, i) => {
          const [x, y] = toCanvas(p)
          if (i === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
        })
        ctx.closePath()
        ctx.stroke()
        ctx.setLineDash([])
      }
      for (let i = 0; i < shown; i++) {
        const m = doc.impacts.wall_m[i]
        if (m) points.push(toCanvas(m))
      }
    } else {
      const k = Math.min(width / frame[0], height / frame[1])
      const ox = (width - frame[0] * k) / 2
      const oy = (height - frame[1] * k) / 2
      toCanvas = (p) => [ox + p[0] * k, oy + p[1] * k]
      spread = 0.04 * frame[0] * k
      if (still) {
        ctx.globalAlpha = 0.45
        ctx.drawImage(still, ox, oy, frame[0] * k, frame[1] * k)
        ctx.globalAlpha = 1
      } else {
        ctx.fillStyle = '#efeadd'
        ctx.fillRect(ox, oy, frame[0] * k, frame[1] * k)
      }
      for (let i = 0; i < shown; i++) points.push(toCanvas(doc.impacts.xy[i]))
    }
    if (view === 'density' && points.length >= MIN_FOR_DENSITY) {
      const grid = density(points, width, height, 48, spread)
      const cw = width / grid.columns
      const ch = height / grid.rows
      for (let r = 0; r < grid.rows; r++) {
        for (let c = 0; c < grid.columns; c++) {
          const v = grid.values[r * grid.columns + c]
          if (v < 0.04) continue
          ctx.fillStyle = BLUE
          ctx.globalAlpha = 0.75 * v
          ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5)
        }
      }
      ctx.globalAlpha = 1
    } else {
      let p = 0
      for (let i = 0; i < shown; i++) {
        if (metres && !doc.impacts.wall_m[i]) continue
        const [x, y] = points[p++]
        mark(ctx, x, y, 6, doc.impacts.stroke[i], doc.impacts.provenance[i])
      }
    }
  }, [doc, shown, still, view, metres])

  const counts: Record<string, number> = {}
  for (let i = 0; i < shown; i++) {
    const g = doc.impacts.stroke[i]
    counts[g] = (counts[g] ?? 0) + 1
  }
  const c = doc.impact_counts
  const unplaced = metres ? doc.impacts.wall_m.slice(0, shown).filter((m) => m === null).length : 0

  return (
    <div data-testid="impact-map">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <p className="eyebrow">
          Wall impacts &middot; {metres ? 'metres on the wall' : 'image pixels'}
        </p>
        <div className="flex gap-2 text-[12px]" role="group" aria-label="Impact view">
          {(['points', 'density'] as const).map((v) => (
            <button
              key={v}
              className={`btn btn-sm ${view === v ? '' : 'btn-ghost'}`}
              aria-pressed={view === v}
              onClick={() => setView(v)}
            >
              {v === 'points' ? 'By stroke' : 'Density'}
            </button>
          ))}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        width={640}
        height={360}
        className="mt-3 block w-full rounded-[8px] border border-[var(--color-line)]"
        data-testid="impact-canvas"
        data-impacts={shown}
        aria-label={`${shown} wall impacts so far`}
      />
      {view === 'density' && shown < MIN_FOR_DENSITY && (
        <p className="mt-2 text-[12px] text-[var(--color-dim)]">
          A density needs at least {MIN_FOR_DENSITY} impacts; {shown} so far, so they are shown as
          points.
        </p>
      )}
      <p className="num mt-2 text-[12px]" data-testid="impact-count">
        {shown} impact{shown === 1 ? '' : 's'} drawn so far, of {c.with_position} with a position
        &middot; {c.wall_rebounds} wall rebounds staged, {c.wall_rebounds - c.with_position}{' '}
        without a position (not drawn) &middot; {c.hits_with_an_impact} of {c.hits} hits have an
        impact
        {unplaced > 0 && ` · ${unplaced} beyond the wall marks' plane (not drawn)`}
      </p>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[12px]" aria-label="Legend">
        {GROUPS.map((g) => (
          <li key={g} className="num">
            <LegendMark group={g} /> {g} {counts[g] ?? 0}
          </li>
        ))}
      </ul>
      <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
        Filled: measured. Dashed outline: interpolated. Dotted outline: inferred (most wall
        rebounds are: placed at the ball&apos;s slowest point in the picture). Grey: the stroke
        is unknown, or no hit was linked. {doc.wall.note}
      </p>
      {doc.wall.marks_problem && (
        <p className="mt-2 text-[12px]" style={{ color: 'var(--color-loss)' }}>
          {doc.wall.marks_problem}
        </p>
      )}
    </div>
  )
}

function LegendMark({ group }: { group: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, 18, 18)
    mark(ctx, 9, 9, 5, group, 'measured')
  }, [group])
  return <canvas ref={ref} width={18} height={18} className="inline-block align-middle" />
}
