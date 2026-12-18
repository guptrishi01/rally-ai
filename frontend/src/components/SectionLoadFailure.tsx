/**
 * Shown in place of a section whose code could not be fetched: the server
 * stopped, the network dropped, or the frontend was rebuilt while this page
 * was open (the old chunk names no longer exist). A reload is the only way
 * back, because React remembers a failed lazy import.
 */
export default function SectionLoadFailure() {
  return (
    <div
      className="panel-sunk flex flex-wrap items-center gap-4 p-6 text-[14px]"
      role="alert"
      data-testid="section-load-failure"
    >
      <span className="text-[var(--color-dim)]">
        This section could not load - the server may have stopped or been updated.
      </span>
      <button
        type="button"
        className="btn"
        onClick={() => window.location.reload()}
        data-testid="section-reload"
      >
        Reload the page
      </button>
    </div>
  )
}
