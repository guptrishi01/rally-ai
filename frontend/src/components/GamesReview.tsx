import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import type { GameDetail, GamePoint, GamesAction, GamesDiscrepancy, GamesReview } from '../types'

interface GamesReviewStepProps {
  jsonFilename: string
  /** Opens one point in the Points step, to confirm its winner there. */
  onReviewPoint: (point: Pick<GamePoint, 'set_number' | 'game_number' | 'point_number'>) => void
  /** Told the open count after every load or decision. */
  onChanged: (open: number, notPlayed: number[]) => void
}

const KIND_LABEL: Record<GamesDiscrepancy['kind'], string> = {
  unfinished_game: 'Unfinished game',
  mixed_server: 'Served by both players',
  set_score: "Set doesn't add up",
  extra_games: 'Games beyond the score',
}

function who(winner: string | null | undefined): string {
  if (winner === 'host') return 'you'
  if (winner === 'guest') return 'your opponent'
  if (winner === 'none') return 'nobody (match stopped)'
  return 'not known'
}

/** Seconds as m:ss, for a game's start in the footage. */
function clock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds))
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** How far before the game's first serve the footage starts: the recording
 *  can run a couple of seconds off the export's clock (measured 1.99 s). */
const LEAD_SECONDS = 5

/**
 * The "Games & sets" step: what the confirmed points add up to. Games come
 * from changes of server (a SwingVision import) or the tracker's serving
 * pattern (a tracked match, whose sets are kept as staged). A game is won
 * by what its points give when they finish it by the rules, otherwise by
 * the reviewer's decision here. This lists every game whose points do not finish
 * it, every game served by both players, and every set that does not add up
 * to the score (the Sets sheet, or one entered at import). Each is settled
 * by confirming the remaining point winners in the Points step, or by an
 * explicit decision here - recorded with who, when and what. Nothing is
 * filled in from the score alone: when exactly one way adds up, it is shown
 * as a suggestion to accept.
 */
export default function GamesReviewStep({
  jsonFilename,
  onReviewPoint,
  onChanged,
}: GamesReviewStepProps) {
  const [review, setReview] = useState<GamesReview | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(
    () =>
      api
        .games(jsonFilename)
        .then((fresh) => {
          setReview(fresh)
          onChanged(fresh.open, fresh.not_played)
        })
        .catch((err) => {
          setError(err instanceof Error ? err.message : 'Failed to load the games.')
        }),
    [jsonFilename, onChanged],
  )

  useEffect(() => {
    void load()
  }, [load])

  async function decide(action: GamesAction) {
    setBusy(true)
    setError(null)
    try {
      const fresh = await api.decideGames(jsonFilename, action)
      setReview(fresh)
      onChanged(fresh.open, fresh.not_played)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'That decision was refused.')
    } finally {
      setBusy(false)
    }
  }

  if (!review) {
    return error ? (
      <div className="mt-6 flex flex-wrap items-center gap-4 text-[14px]" role="alert">
        <span style={{ color: 'var(--color-loss)' }}>Could not load the games. {error}</span>
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          data-testid="games-load-retry"
          onClick={() => {
            setError(null)
            void load()
          }}
        >
          Try again
        </button>
      </div>
    ) : (
      <p className="mt-6 text-[14px] text-[var(--color-dim)]">Loading the games…</p>
    )
  }

  const source = review.target?.source === 'entered' ? 'the score you entered' : 'the Sets sheet'
  const active = new Set(review.decisions.map((d) => d.id))

  return (
    <div className="mt-6" data-testid="games-review">
      <p className="eyebrow">Do the games add up?</p>
      <p className="mt-2 text-[14px] leading-relaxed">
        {review.target
          ? `They must add up to ${review.target.sets
              .map((s) => `${s.games_won}-${s.games_lost}`)
              .join(', ')} (${source}).`
          : 'There is no score to check them against - enter the final score at import to check the sets.'}{' '}
        {review.tracked
          ? 'Games and sets are as the tracker staged them, from its serving pattern.'
          : 'Games come from changes of server.'}{' '}
        A game counts for whoever its points give it to when they finish it by the rules;
        otherwise you decide it here.
      </p>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-left text-[13px]" data-testid="games-sets">
          <thead>
            <tr className="border-b border-[var(--color-line)]">
              {['Set', 'Games', 'Counted', 'Score', 'Stored'].map((h) => (
                <th key={h} className="eyebrow py-2 pr-4 font-normal">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {review.sets.map((s) => (
              <tr key={s.set_number} className="border-b border-[var(--color-line)]">
                <td className="num py-2 pr-4">{s.set_number}</td>
                <td className="num py-2 pr-4">{s.games.length}</td>
                <td className="num py-2 pr-4">
                  {s.counted[0]}-{s.counted[1]}
                  {s.games.length > 0 && (s.unreviewed_points > 0 || s.known_games < s.games.length) && (
                    <span
                      className="block font-sans text-[12px] leading-snug text-[var(--color-dim)]"
                      data-testid={`games-counted-note-${s.set_number}`}
                    >
                      {s.unreviewed_points > 0 ? 'from unreviewed point winners - ' : ''}
                      {s.known_games} of {s.games.length} games have a known finish
                    </span>
                  )}
                </td>
                <td className="num py-2 pr-4">{s.target ? `${s.target[0]}-${s.target[1]}` : '-'}</td>
                <td className="num py-2 pr-4">
                  {s.tally[0]}-{s.tally[1]}
                  {s.accepted ? ` (${s.accepted === 'score' ? 'score kept' : 'as counted'})` : ''}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!review.footage.available && review.footage.reason && review.open > 0 && (
        <p className="mt-4 text-[13px] leading-relaxed text-[var(--color-dim)]" data-testid="games-footage-reason">
          Footage of these games can&rsquo;t be shown: {review.footage.reason}
        </p>
      )}

      {error && (
        <p className="mt-4 text-[14px]" style={{ color: 'var(--color-loss)' }}>
          {error}
        </p>
      )}

      {review.open === 0 && (review.waiting ?? 0) > 0 && (
        <p className="mt-6 text-[14px] leading-relaxed" data-testid="games-waiting">
          {review.waiting} game(s) below wait on point winners: confirm those points in the
          Points step and each game is checked again.
        </p>
      )}

      {review.discrepancies.length === 0 ? (
        <p className="h3 mt-6" style={{ color: 'var(--color-win)' }} data-testid="games-clear">
          Every game and set adds up.
        </p>
      ) : (
        <div className="mt-2">
          {review.discrepancies.map((item) => (
            <Discrepancy
              key={item.id}
              item={item}
              review={review}
              busy={busy}
              decide={decide}
              onReviewPoint={onReviewPoint}
            />
          ))}
        </div>
      )}

      {review.audit.length > 0 && (
        <details className="panel-sunk mt-6 p-4" data-testid="games-audit">
          <summary className="eyebrow cursor-pointer">
            Your decisions on games and sets ({review.audit.length})
          </summary>
          {review.audit.map((entry) => (
            <div
              key={entry.id}
              className="mt-3 flex flex-wrap items-baseline justify-between gap-3 text-[13px]"
            >
              <span className="min-w-0 break-words">
                {entry.what}
                <span className="num ml-2 text-[var(--color-dim)]">
                  {entry.by} · {entry.at.replace('T', ' ').replace('+00:00', ' UTC')}
                </span>
              </span>
              {active.has(entry.id) && (
                <button
                  className="link text-[13px]"
                  disabled={busy}
                  onClick={() => decide({ action: 'undo', decision: entry.id })}
                >
                  Undo
                </button>
              )}
            </div>
          ))}
        </details>
      )}
    </div>
  )
}

interface DiscrepancyProps {
  item: GamesDiscrepancy
  review: GamesReview
  busy: boolean
  decide: (action: GamesAction) => void
  onReviewPoint: GamesReviewStepProps['onReviewPoint']
}

function Discrepancy({ item, review, busy, decide, onReviewPoint }: DiscrepancyProps) {
  const set = review.sets.find((s) => s.set_number === item.set_number)
  const isSetLevel = item.kind === 'set_score' || item.kind === 'extra_games'
  const firstOfMatch = review.sets[0]?.games[0]?.first
  return (
    <div className="mt-6 border-t border-[var(--color-line)] pt-5" data-testid="games-discrepancy">
      <p className="eyebrow" style={{ color: 'var(--color-accent)' }}>
        {KIND_LABEL[item.kind]}
      </p>
      <p className="mt-2 break-words text-[14px] leading-relaxed">{item.message}</p>

      {item.suggestion && (
        <div className="panel-sunk mt-3 p-4" data-testid="games-suggestion">
          <p className="text-[13px] leading-relaxed">
            <strong>Suggestion only: won by {who(item.suggestion.winner)}.</strong>{' '}
            {item.suggestion.reason}.
          </p>
          <button
            className="btn btn-ghost btn-sm mt-3"
            disabled={busy}
            onClick={() =>
              decide({
                action: 'game_won',
                point: item.details[0].first,
                winner: item.suggestion!.winner,
                via: 'suggestion',
              })
            }
          >
            Accept this suggestion
          </button>
        </div>
      )}

      {isSetLevel && set && (
        <div className="mt-3 flex flex-wrap gap-2">
          {set.target && (
            <button
              className="btn btn-ghost btn-sm"
              disabled={busy}
              onClick={() => decide({ action: 'accept_set', set_number: set.set_number, use: 'score' })}
            >
              Keep the score ({set.target[0]}-{set.target[1]})
            </button>
          )}
          <button
            className="btn btn-ghost btn-sm"
            disabled={busy}
            onClick={() => decide({ action: 'accept_set', set_number: set.set_number, use: 'counted' })}
          >
            Keep as counted ({set.counted[0]}-{set.counted[1]})
          </button>
        </div>
      )}

      {item.details.map((game) => (
        <Game
          key={game.first}
          game={game}
          review={review}
          busy={busy}
          decide={decide}
          compact={isSetLevel}
          canMerge={game.first !== firstOfMatch}
          onReviewPoint={onReviewPoint}
        />
      ))}
    </div>
  )
}

interface GameProps {
  game: GameDetail
  review: GamesReview
  busy: boolean
  decide: (action: GamesAction) => void
  compact: boolean
  canMerge: boolean
  onReviewPoint: GamesReviewStepProps['onReviewPoint']
}

function Game({ game, review, busy, decide, compact, canMerge, onReviewPoint }: GameProps) {
  const [open, setOpen] = useState(!compact)
  const video =
    review.footage.available && game.start_time != null && game.part != null
      ? review.footage.videos[game.part]
      : null
  const start = game.start_time != null ? Math.max(0, game.start_time - LEAD_SECONDS) : 0
  return (
    <div className="panel-sunk mt-3 p-4" data-testid="games-game">
      <button
        className="flex w-full flex-wrap items-baseline justify-between gap-2 text-left"
        onClick={() => setOpen((o) => !o)}
      >
        <span className="num text-[13px]">
          Set {game.set_number} · Game {game.game_number}
          {game.tiebreak ? ' (tiebreak)' : ''} · {game.points.length} points
        </span>
        <span className="eyebrow">
          served by {game.server === 'mixed' ? 'both' : who(game.server)} · winner {who(game.winner)}
          {game.decided ? ' (your decision)' : ''}
        </span>
      </button>

      {open && (
        <>
          {video ? (
            <div className="mt-3">
              <video
                className="w-full max-w-full rounded"
                controls
                preload="none"
                src={`${video}#t=${start.toFixed(1)}`}
                data-testid="games-video"
              />
              <p className="mt-1 text-[12px] text-[var(--color-dim)]">
                Starts at {clock(start)}, {LEAD_SECONDS} s before the game&rsquo;s first serve (the
                recording can run a couple of seconds off the export&rsquo;s clock).
              </p>
            </div>
          ) : null}

          <div className="mt-3 overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13px]">
              <thead>
                <tr className="border-b border-[var(--color-line)]">
                  {['#', 'Server', 'Side', 'Winner', ''].map((h) => (
                    <th key={h || 'actions'} className="eyebrow py-2 pr-3 font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {game.points.map((p, index) => (
                  <tr key={p.source_point_number} className="border-b border-[var(--color-line)]">
                    <td className="num py-2 pr-3 text-[var(--color-dim)]">{p.source_point_number}</td>
                    <td className="py-2 pr-3">{p.server === 'host' ? 'You' : 'Opponent'}</td>
                    <td className="py-2 pr-3 text-[var(--color-dim)]">{p.side ?? '-'}</td>
                    <td className="py-2 pr-3">
                      {p.point_won == null ? 'not known' : p.point_won ? 'You' : 'Opponent'}
                      {p.needs_review && (
                        <span className="eyebrow ml-2" style={{ color: 'var(--color-accent)' }}>
                          unconfirmed
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3">
                      <div className="flex flex-wrap gap-x-3 gap-y-1">
                        {(p.needs_review || p.point_won == null) && (
                          <button
                            className="link text-[12px]"
                            onClick={() => onReviewPoint(p)}
                            data-testid="games-review-point"
                          >
                            Confirm
                          </button>
                        )}
                        <button
                          className="link text-[12px]"
                          disabled={busy}
                          onClick={() => decide({ action: 'not_played', point: p.source_point_number })}
                        >
                          Not played
                        </button>
                        {index > 0 && (
                          <button
                            className="link text-[12px]"
                            disabled={busy}
                            onClick={() => decide({ action: 'split', before: p.source_point_number })}
                          >
                            Split here
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            <button
              className="btn btn-ghost btn-sm"
              disabled={busy}
              onClick={() => decide({ action: 'game_won', point: game.first, winner: 'host' })}
              data-testid="games-won-by-you"
            >
              Won by you
            </button>
            <button
              className="btn btn-ghost btn-sm"
              disabled={busy}
              onClick={() => decide({ action: 'game_won', point: game.first, winner: 'guest' })}
            >
              Won by opponent
            </button>
            {game.last && (
              <button
                className="btn btn-ghost btn-sm"
                disabled={busy}
                onClick={() => decide({ action: 'game_won', point: game.first, winner: 'none' })}
              >
                Match stopped here
              </button>
            )}
            {canMerge && (
              <button
                className="btn btn-ghost btn-sm"
                disabled={busy}
                onClick={() => decide({ action: 'merge', before: game.first })}
              >
                Merge with the game before
              </button>
            )}
          </div>
        </>
      )}
    </div>
  )
}
