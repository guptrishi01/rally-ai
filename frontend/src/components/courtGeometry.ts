// Court geometry in metres (ITF), shared by the placement map and the match
// footage review's court map. The origin is the centre mark of the near
// baseline; +y runs away (the far baseline at LENGTH). The placement map
// turns every bounce to face the hitter's way first; footage review draws
// them where they fell, the camera's end at the bottom.
export const LENGTH = 23.77
export const NET = LENGTH / 2
export const HALF_DOUBLES = 5.485
export const HALF_SINGLES = 4.115
export const SERVICE = 6.4
// What is drawn around the court, so long and wide balls still show.
export const MARGIN_X = 2.2
export const MARGIN_Y = 3.2
export const SCALE = 20 // viewBox units per metre
export const VIEW_W = (HALF_DOUBLES + MARGIN_X) * 2 * SCALE
export const VIEW_H = (LENGTH + MARGIN_Y * 2) * SCALE

/** Court metres -> viewBox units; the near baseline is at the bottom. */
export function sx(x: number) {
  return (x + HALF_DOUBLES + MARGIN_X) * SCALE
}
export function sy(y: number) {
  return (LENGTH + MARGIN_Y - y) * SCALE
}
