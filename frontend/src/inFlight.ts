/**
 * Which matches have a request in flight, kept per match: one match's
 * request finishing must not read as another's having finished (the Journal
 * reflection is a paid call, so a cleared spinner invited a second one).
 * Pure, tested from tests/webapp/test_in_flight.py with Node.
 */

/** The set with `id` added, or null when `id` is already in flight (do not send again). */
export function begin(inFlight: ReadonlySet<number>, id: number): ReadonlySet<number> | null {
  if (inFlight.has(id)) return null
  return new Set([...inFlight, id])
}

/** The set without `id`; every other match's request is still in flight. */
export function finish(inFlight: ReadonlySet<number>, id: number): ReadonlySet<number> {
  return new Set([...inFlight].filter((other) => other !== id))
}
