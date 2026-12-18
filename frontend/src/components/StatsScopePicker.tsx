import type { SetScope } from '../types'

import { describeScope, type StatsScope } from './statsScope'

/** Set -> game picker for one match's stats. Picking a set clears the game. */
export default function StatsScopePicker({
  sets,
  scope,
  onChange,
}: {
  sets: SetScope[]
  scope: StatsScope
  onChange: (next: StatsScope) => void
}) {
  const set = sets.find((s) => s.set_number === scope.setNumber) ?? null
  const game = set?.games.find((g) => g.game_number === scope.gameNumber) ?? null

  return (
    <div data-testid="stats-scope" className="mt-6">
      <div className="flex flex-wrap items-end gap-4">
        <label className="block">
          <span className="field-label">Set</span>
          <select
            data-testid="scope-set"
            value={scope.setNumber ?? ''}
            onChange={(e) =>
              onChange({
                setNumber: e.target.value === '' ? null : Number(e.target.value),
                gameNumber: null,
              })
            }
            className="field num w-auto"
          >
            <option value="">Whole match</option>
            {sets.map((s) => (
              <option key={s.set_id} value={s.set_number}>
                Set {s.set_number} · {s.games_won}-{s.games_lost}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="field-label">Game</span>
          <select
            data-testid="scope-game"
            value={scope.gameNumber ?? ''}
            disabled={set === null || set.games.length === 0}
            onChange={(e) =>
              onChange({
                setNumber: scope.setNumber,
                gameNumber: e.target.value === '' ? null : Number(e.target.value),
              })
            }
            className="field num w-auto"
          >
            <option value="">{set === null ? 'Pick a set first' : 'Whole set'}</option>
            {(set?.games ?? []).map((g) => (
              <option key={g.game_number} value={g.game_number}>
                Game {g.game_number} ·{' '}
                {g.is_tiebreak ? 'tiebreak' : g.is_serving ? 'you served' : 'you returned'}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p data-testid="scope-statement" className="mt-4 text-[14px] text-[var(--color-dim)]">
        <span className="eyebrow mr-2">Showing</span>
        <span className="text-[var(--color-ink)]">{describeScope(scope, sets)}</span>
        {scope.gameNumber !== null &&
          (game?.is_tiebreak
            ? '. Holds, breaks and deuce points are never counted in a tiebreak.'
            : '. A game counts as held or broken only if it finished by the rules or was decided in review.')}
      </p>
    </div>
  )
}
