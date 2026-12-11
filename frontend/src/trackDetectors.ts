/**
 * The ball detectors a tracking run can be started with, as the server
 * accepts them (`webapp/api.py` TRACK_DETECTORS - anything else is refused
 * there). Shared by the Overview's "No export - track the video" form and the
 * Start button on a video sent from the phone.
 *
 * The times are estimates from measurements on the owner's laptop, not
 * promises: docs/match-day.md and the 2026-12-09 rehearsal report give the
 * figures. The default measured 282-468 s of computing per minute of video on
 * a quiet laptop (2026-12-02/03); on the rehearsal day, with the laptop shared,
 * the default took 1143 s and classic 421 s per video minute.
 */
export interface TrackDetector {
  value: 'default' | 'classic'
  label: string
  /** Plain-language time for a 90-minute match on a quiet laptop. */
  estimate: string
  /** What the choice gives up or gains, in a sentence. */
  tradeoff: string
}

export const TRACK_DETECTORS: TrackDetector[] = [
  {
    value: 'default',
    label: 'Default — most points found',
    estimate: 'about 7–12 hours for a 90-minute match',
    tradeoff:
      'The learned ball model with the classic detector. Slower, and in the rehearsal it left fewer points without a winner.',
  },
  {
    value: 'classic',
    label: 'Classic — faster',
    estimate: 'about 4–8 hours for a 90-minute match',
    tradeoff:
      'Roughly 2–3 times quicker, but it finds fewer bounces, so more points come back to you with no winner to confirm.',
  },
]

/** Said once beside the choice: these are estimates, and a busy laptop is slower. */
export const TRACK_TIME_CAVEAT =
  'Estimates from this laptop, not promises. If the laptop is busy (other programs, on battery, hot), expect up to about twice as long.'
