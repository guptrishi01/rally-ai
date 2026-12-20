/** What the phone is sending: a match, or a wall-practice session. */
export type SendMode = 'match' | 'practice'

/** The one plain line under the toggle saying what the mode means. */
export const MODE_MEANING: Record<SendMode, string> = {
  match: 'Counts towards your statistics and the rest of the app.',
  practice:
    'Just for a look: its numbers are shown for this session only and never count towards your statistics.',
}
