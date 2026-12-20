import type { ReviewDocument, ReviewWindow } from './reviewApi'
import { lastAtOrBefore, skeletonAt, STROKE_SHAPES, type Fit, type Skeleton } from './reviewMath'

/**
 * Canvas drawing for the footage-review page. One visual rule for
 * provenance, as everywhere in Rally AI: measured solid, interpolated
 * dashed, inferred broken (dotted), unknown grey. No speed is ever drawn.
 */

export const INK = '#0b1533'
export const BLUE = '#1d66bf'
export const UNKNOWN_GREY = '#9aa0ae'
const BALL = '#eaff22'
const BODY = '#fbf8f0'

export function dashFor(provenance: string | null | undefined): number[] {
  if (provenance === 'interpolated') return [7, 4]
  if (provenance === 'inferred') return [2, 3]
  return []
}

/** One mark of a stroke group's shape, filled when measured, outlined otherwise. */
export function mark(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  group: string,
  provenance: string,
) {
  const shape = STROKE_SHAPES[group] ?? 'ring'
  const known = shape !== 'ring'
  const colour = known ? BLUE : UNKNOWN_GREY
  ctx.save()
  ctx.beginPath()
  if (shape === 'circle' || shape === 'ring') ctx.arc(x, y, size, 0, Math.PI * 2)
  else if (shape === 'square') ctx.rect(x - size * 0.9, y - size * 0.9, size * 1.8, size * 1.8)
  else if (shape === 'triangle') {
    ctx.moveTo(x, y - size * 1.1)
    ctx.lineTo(x + size, y + size * 0.8)
    ctx.lineTo(x - size, y + size * 0.8)
    ctx.closePath()
  } else {
    ctx.moveTo(x, y - size * 1.2)
    ctx.lineTo(x + size * 1.2, y)
    ctx.lineTo(x, y + size * 1.2)
    ctx.lineTo(x - size * 1.2, y)
    ctx.closePath()
  }
  // A thin paper halo keeps the mark legible on any picture.
  ctx.lineWidth = 4
  ctx.strokeStyle = 'rgba(251,248,240,0.85)'
  ctx.setLineDash([])
  ctx.stroke()
  ctx.lineWidth = 2
  ctx.strokeStyle = colour
  ctx.setLineDash(dashFor(provenance))
  ctx.stroke()
  if (provenance === 'measured' && known) {
    ctx.fillStyle = colour
    ctx.fill()
  }
  ctx.restore()
}

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  skeleton: Skeleton,
  limbs: [number, number][],
  fit: Fit,
) {
  const at = (p: [number, number]) =>
    [fit.offsetX + p[0] * fit.scale, fit.offsetY + p[1] * fit.scale] as const
  const interpolated = skeleton.provenance === 'interpolated'
  ctx.save()
  ctx.lineCap = 'round'
  for (const pass of [0, 1]) {
    // A dark, wide halo: pale limbs vanish against a white shirt without it.
    ctx.lineWidth = pass === 0 ? 6.5 : 2.5
    ctx.strokeStyle = pass === 0 ? 'rgba(11,21,51,0.88)' : BODY
    ctx.setLineDash(interpolated ? [10, 4] : [])
    ctx.beginPath()
    for (const [a, b] of limbs) {
      const p = skeleton.joints[a]
      const q = skeleton.joints[b]
      if (!p || !q) continue
      const [x0, y0] = at(p)
      const [x1, y1] = at(q)
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
    }
    ctx.stroke()
  }
  ctx.setLineDash([])
  for (const joint of skeleton.joints) {
    if (!joint) continue
    const [x, y] = at(joint)
    ctx.beginPath()
    ctx.arc(x, y, 4.6, 0, Math.PI * 2)
    ctx.fillStyle = 'rgba(11,21,51,0.88)'
    ctx.fill()
    ctx.beginPath()
    ctx.arc(x, y, 3.2, 0, Math.PI * 2)
    if (interpolated) {
      ctx.lineWidth = 1.5
      ctx.strokeStyle = BODY
      ctx.stroke()
    } else {
      ctx.fillStyle = BODY
      ctx.fill()
    }
  }
  ctx.restore()
}

function drawBall(ctx: CanvasRenderingContext2D, ball: ReviewWindow['ball'], t: number, fit: Fit) {
  const last = lastAtOrBefore(ball.t, t + 0.002)
  if (last < 0) return
  let first = last
  while (first > 0 && ball.t[first - 1] >= t - 0.5) first--
  if (t - ball.t[last] > 0.1) return // not where the ball is now: no trail left hanging
  ctx.save()
  for (let i = first; i <= last; i++) {
    const [px, py] = ball.xy[i]
    const x = fit.offsetX + px * fit.scale
    const y = fit.offsetY + py * fit.scale
    const now = i === last
    ctx.beginPath()
    ctx.arc(x, y, now ? 5 : 2.5, 0, Math.PI * 2)
    if (ball.seen[i]) {
      ctx.fillStyle = BALL
      ctx.fill()
      ctx.lineWidth = 1
      ctx.strokeStyle = INK
      ctx.stroke()
    } else {
      ctx.setLineDash([3, 2])
      ctx.lineWidth = 1.5
      ctx.strokeStyle = BALL
      ctx.stroke()
      ctx.setLineDash([])
    }
  }
  ctx.restore()
}

export interface Layers {
  skeleton: boolean
  ball: boolean
  impacts: boolean
}

/** Everything over the video at `t`. Returns whether a skeleton was drawn. */
export function drawFrame(
  ctx: CanvasRenderingContext2D,
  doc: ReviewDocument,
  win: ReviewWindow | null,
  t: number,
  fit: Fit,
  layers: Layers,
): boolean {
  let drew = false
  const sk = doc.skeleton
  if (layers.skeleton && win && sk.available && sk.limbs) {
    const half = 0.5 / (doc.fps || 30)
    const skeleton = skeletonAt(
      win.pose,
      t,
      half,
      sk.min_keypoint_confidence ?? 0.3,
      sk.max_gap_seconds ?? 0.25,
    )
    if (skeleton) {
      drawSkeleton(ctx, skeleton, sk.limbs, fit)
      drew = true
    }
  }
  if (layers.impacts) {
    const count = lastAtOrBefore(doc.impacts.t, t) + 1
    const size = Math.max(4, fit.width / 140)
    for (let i = 0; i < count; i++) {
      const [px, py] = doc.impacts.xy[i]
      const recent = t - doc.impacts.t[i] < 0.6
      mark(
        ctx,
        fit.offsetX + px * fit.scale,
        fit.offsetY + py * fit.scale,
        recent ? size * 1.5 : size,
        doc.impacts.stroke[i],
        doc.impacts.provenance[i],
      )
    }
  }
  if (layers.ball && win) drawBall(ctx, win.ball, t, fit)
  // A hit's mark and stroke stay for 0.8 s after it.
  const last = lastAtOrBefore(doc.hits.t, t)
  ctx.save()
  ctx.font = `600 ${Math.max(11, Math.round(fit.width / 70))}px Geist, system-ui, sans-serif`
  for (let i = last; i >= 0 && t - doc.hits.t[i] <= 0.8; i--) {
    const xy = doc.hits.xy[i]
    const name = doc.hits.stroke_name[i]
    const label =
      !name || name === 'unknown' || name === 'Unclear'
        ? doc.hits.side[i]
          ? `stroke unknown (${doc.hits.side[i]} side)`
          : 'stroke unknown'
        : name
    const prov = doc.hits.provenance[i]
    const text = prov === 'inferred' ? `${label} (inferred)` : prov === 'interpolated' ? `~${label}` : label
    const x = xy ? fit.offsetX + xy[0] * fit.scale : fit.offsetX + 12
    const y = xy ? fit.offsetY + xy[1] * fit.scale : fit.offsetY + 28
    if (xy) mark(ctx, x, y, Math.max(6, fit.width / 90), doc.hits.stroke[i], prov)
    const w = ctx.measureText(text).width
    ctx.fillStyle = 'rgba(11,21,51,0.72)'
    ctx.fillRect(x + 10, y - 22, w + 12, 22)
    ctx.fillStyle = BODY
    ctx.fillText(text, x + 16, y - 6)
  }
  ctx.restore()
  return drew
}
