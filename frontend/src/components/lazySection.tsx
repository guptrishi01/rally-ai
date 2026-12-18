import { lazy, type ComponentType } from 'react'
import SectionLoadFailure from './SectionLoadFailure'

/**
 * React.lazy that never throws a failed import into the tree.
 *
 * Without it, a rejected dynamic import has no error boundary to stop at,
 * and React unmounts the whole app: a blank page, header included.
 *
 * Args:
 *   load: The dynamic import, e.g. () => import('./tabs/Journal').
 *
 * Returns:
 *   A lazy component that renders SectionLoadFailure if the import fails.
 */
export function lazySection<P extends object>(
  load: () => Promise<{ default: ComponentType<P> }>,
) {
  return lazy(() =>
    load().catch(() => ({ default: SectionLoadFailure as unknown as ComponentType<P> })),
  )
}
