import type { SetScope } from '../types'

export interface StatsScope {
  setNumber: number | null
  gameNumber: number | null
}

/** Says the selected scope in words, e.g. "Set 1, game 3 (you served, 5 points)". */
export function describeScope(scope: StatsScope, sets: SetScope[]): string {
  if (scope.setNumber === null) return 'Whole match'
  const set = sets.find((s) => s.set_number === scope.setNumber)
  if (scope.gameNumber === null) {
    return set
      ? `Set ${scope.setNumber} (${set.games_won}-${set.games_lost} in games)`
      : `Set ${scope.setNumber}`
  }
  const game = set?.games.find((g) => g.game_number === scope.gameNumber)
  if (!game) return `Set ${scope.setNumber}, game ${scope.gameNumber}`
  const who = game.is_tiebreak ? 'tiebreak' : game.is_serving ? 'you served' : 'you returned'
  const points = `${game.points} point${game.points === 1 ? '' : 's'}`
  return `Set ${scope.setNumber}, game ${scope.gameNumber} (${who}, ${points})`
}
