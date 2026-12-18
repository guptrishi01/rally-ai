import type { FootageCheck, FootageEvidence, FootageReading } from '../types'

interface FootageReadingsProps {
  check: FootageCheck
  /** How the point is recorded now (the sheet or the tracker), to say
   *  whether each reading matches it. Null when nothing is recorded. */
  recordedEndType: string | null
  recordedWon: boolean | null
}

const EVIDENCE: Record<FootageEvidence, string> = {
  stills_and_ball_path: 'stills + ball-path image',
  stills: 'stills alone',
}

type Winner = 'tracked' | 'opponent' | 'unclear'

/** The reading's winner in its own words; older records only stored
 *  point_won, where an unclear ending was saved as a loss. */
function winnerOf(reading: FootageReading): Winner {
  if (reading.winner) return reading.winner
  if (reading.point_end_type === 'unclear' || reading.point_won == null) return 'unclear'
  return reading.point_won ? 'tracked' : 'opponent'
}

function winnerText(winner: Winner): string {
  if (winner === 'tracked') return 'You won it'
  if (winner === 'opponent') return 'Your opponent won it'
  return 'Winner unclear'
}

function readable(reading: FootageReading): boolean {
  return winnerOf(reading) !== 'unclear' && reading.point_end_type !== 'unclear'
}

/** Whether one reading matches what is recorded - a comparison, never a
 *  measure of which one is right. */
function againstRecord(
  reading: FootageReading,
  recordedEndType: string | null,
  recordedWon: boolean | null,
): string {
  if (recordedEndType == null || recordedWon == null) return 'Nothing recorded to compare with'
  if (!readable(reading)) return 'Too unclear to compare with the record'
  const same =
    reading.point_end_type === recordedEndType && (winnerOf(reading) === 'tracked') === recordedWon
  return same ? 'Same as recorded' : 'Differs from what was recorded'
}

function headline(check: FootageCheck): string {
  if (check.verdict === 'disagrees') return 'Contradicts what was recorded'
  if (check.verdict === 'not_in_footage') return 'Not in this footage'
  return `Couldn't settle it (${check.confidence})`
}

/**
 * What the footage check said about one point.
 *
 * One reading renders exactly as it always has. When a second reading was
 * taken (the stills alone, after a medium-confidence first reading with
 * the ball-path image), both are shown side by side with what each saw,
 * whether they tell the same story, and whether each matches the record -
 * plus the plain caveat that two readings by one model of one video are a
 * consistency check, not two independent sources.
 */
export default function FootageReadings({
  check,
  recordedEndType,
  recordedWon,
}: FootageReadingsProps) {
  const header = (
    <div className="flex flex-wrap items-baseline justify-between gap-3">
      <p className="eyebrow">From the footage</p>
      <p
        className="eyebrow"
        style={{ color: check.verdict === 'disagrees' ? 'var(--color-loss)' : 'var(--color-dim)' }}
      >
        {headline(check)}
      </p>
    </div>
  )

  const second = check.second_reading
  if (!second) {
    return (
      <div className="panel-sunk mt-5 p-4" data-testid="footage-check">
        {header}
        <p className="mt-2 text-[14px] leading-relaxed">
          {check.verdict === 'disagrees' && (
            <strong>{check.point_end_type.replace(/_/g, ' ')} — </strong>
          )}
          {check.reasoning}
        </p>
      </div>
    )
  }

  const readings: { title: string; reading: FootageReading }[] = [
    {
      title: `First reading · ${EVIDENCE[check.evidence ?? 'stills_and_ball_path']}`,
      reading: check,
    },
    { title: `Second reading · ${EVIDENCE[second.evidence ?? 'stills']}`, reading: second },
  ]
  const bothReadable = readable(check) && readable(second)
  const sameWinner = winnerOf(check) === winnerOf(second)
  const sameEnding = check.point_end_type === second.point_end_type
  const together = !bothReadable
    ? 'At least one reading could not tell how the point ended, so they cannot be compared.'
    : sameWinner && sameEnding
      ? 'The two readings tell the same story.'
      : sameWinner
        ? 'The two readings agree on the winner but not on how the point ended.'
        : 'The two readings disagree on who won the point.'

  return (
    <div className="panel-sunk mt-5 p-4" data-testid="footage-check">
      {header}
      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        {readings.map(({ title, reading }) => (
          <div
            key={title}
            className="border-t border-[var(--color-line)] pt-3"
            data-testid="footage-reading"
          >
            <p className="eyebrow">{title}</p>
            <p className="mt-2 text-[14px]">
              <strong>{winnerText(winnerOf(reading))}</strong>
              {reading.point_end_type !== 'unclear' && (
                <> · {reading.point_end_type.replace(/_/g, ' ')}</>
              )}
            </p>
            <p className="num mt-1 text-[12px] text-[var(--color-dim)]">
              {reading.confidence} confidence ·{' '}
              {againstRecord(reading, recordedEndType, recordedWon)}
            </p>
            <p className="mt-2 text-[13px] leading-relaxed">{reading.reasoning}</p>
          </div>
        ))}
      </div>
      <p className="mt-4 text-[13px] leading-relaxed" data-testid="footage-readings-together">
        {together}
      </p>
      <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
        Both readings come from the same model looking at the same video, so their agreeing is
        a consistency check, not two independent sources.
      </p>
    </div>
  )
}
