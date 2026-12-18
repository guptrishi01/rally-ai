import { dashFor } from '../practice/reviewDraw'
import { lastAtOrBefore, type Fit } from '../practice/reviewMath'
import type { MatchReviewDocument } from './matchReviewApi'
import { project, provenanceText } from './matchReviewMath'

/**
 * Canvas drawing over a match recording: where the last shots landed (from
 * the calibration's court-to-picture homography) and the shot just hit.
 * One visual rule: measured solid, interpolated dashed, inferred dotted and
 * labelled "(inferred)", unknown grey "?". An estimated landing is a dotted
 * ring with a cross, never a filled bounce. No speed is drawn.
 */

const HOST = '#1d66bf'
const GUEST = '#0b1533'
const GREY = '#9aa0ae'
const PAPER = '#fbf8f0'
const LANDING_SECONDS = 1.5
const CAPTION_SECONDS = 1.2

function landing(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  colour: string,
  provenance: string | null,
  estimated: boolean,
) {
  ctx.save()
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  ctx.lineWidth = 4
  ctx.strokeStyle = 'rgba(251,248,240,0.85)'
  ctx.stroke()
  ctx.lineWidth = 2
  ctx.strokeStyle = colour
  ctx.setLineDash(estimated ? [2, 3] : dashFor(provenance))
  ctx.stroke()
  if (estimated) {
    ctx.setLineDash([])
    ctx.beginPath()
    ctx.moveTo(x - r * 0.6, y - r * 0.6)
    ctx.lineTo(x + r * 0.6, y + r * 0.6)
    ctx.moveTo(x - r * 0.6, y + r * 0.6)
    ctx.lineTo(x + r * 0.6, y - r * 0.6)
    ctx.stroke()
  } else if (provenance === 'measured') {
    ctx.fillStyle = colour
    ctx.fill()
  }
  ctx.restore()
}

/** Draws the overlay at `t`. Returns how many landings were drawn. */
export function drawMatchFrame(
  ctx: CanvasRenderingContext2D,
  doc: MatchReviewDocument,
  t: number,
  fit: Fit,
): number {
  const s = doc.shots
  let drawn = 0
  const h = doc.calibration?.homography
  if (h) {
    for (let i = 0; i < s.id.length; i++) {
      const at = s.t[i]
      if (s.point[i] < 0 || at === null || at > t || t - at > LANDING_SECONDS) continue
      const where = s.bounce[i] ?? s.landing[i]
      if (!where) continue
      const px = project(h, where[0], where[1])
      if (!px) continue
      const colour = s.host[i] === null ? GREY : s.host[i] ? HOST : GUEST
      landing(
        ctx,
        fit.offsetX + px[0] * fit.scale,
        fit.offsetY + px[1] * fit.scale,
        Math.max(6, fit.width / 120),
        colour,
        s.bounce[i] ? s.bounce_provenance[i] : 'inferred',
        !s.bounce[i],
      )
      drawn++
    }
  }
  // The shot just hit, in words, for 1.2 s.
  const times = s.t.map((v) => v ?? -Infinity)
  let last = lastAtOrBefore(times, t)
  while (last >= 0 && s.point[last] < 0) last--
  const at = last >= 0 ? s.t[last] : null
  if (last >= 0 && at !== null && t - at <= CAPTION_SECONDS) {
    const who = s.host[last] === null ? '?' : s.host[last] ? doc.players.host : doc.players.guest
    const stroke = provenanceText(s.stroke[last], s.stroke_provenance[last])
    const result = provenanceText(s.result[last], s.result_provenance[last])
    const fixed = s.correction[last] === 'edited' || s.correction[last] === 'added' ? ' · corrected in review' : ''
    const text = `${who} · ${stroke} · ${result}${fixed}`
    ctx.save()
    ctx.font = `600 ${Math.max(12, Math.round(fit.width / 60))}px Geist, system-ui, sans-serif`
    const w = ctx.measureText(text).width
    const x = fit.offsetX + 12
    const y = fit.offsetY + 12
    ctx.fillStyle = 'rgba(11,21,51,0.75)'
    ctx.fillRect(x, y, w + 16, 28)
    ctx.fillStyle = stroke === '?' && result === '?' ? GREY : PAPER
    ctx.fillText(text, x + 8, y + 19)
    ctx.restore()
  }
  return drawn
}
