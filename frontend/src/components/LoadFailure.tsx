import { ApiError } from '../api'

/**
 * What a tab shows when its first request failed: the reason and a way to
 * ask again. Before this, a failed load left the tab on its skeleton for
 * good (and an unhandled rejection in the console) until the page was
 * reloaded.
 */
export default function LoadFailure({
  what,
  error,
  onRetry,
}: {
  what: string
  error: unknown
  onRetry: () => void
}) {
  const reason = error instanceof ApiError ? ` ${error.message}` : ' Check the server is running.'
  return (
    <div
      className="panel-sunk flex flex-wrap items-center gap-4 p-6 text-[14px]"
      role="alert"
      data-testid="load-failure"
    >
      <span className="text-[var(--color-dim)]">
        Could not load {what}.{reason}
      </span>
      <button type="button" className="btn" onClick={onRetry} data-testid="load-retry">
        Try again
      </button>
    </div>
  )
}
