import { useRef } from 'react'
import { MODE_MEANING, type SendMode } from './sendMode'

const OPTIONS: { value: SendMode; label: string }[] = [
  { value: 'match', label: 'Match' },
  { value: 'practice', label: 'Practice' },
]

/**
 * A two-position slider at the top of the phone form: Match | Practice.
 *
 * A radiogroup of two radios (role="radio", aria-checked), with a sliding
 * indicator under the chosen one. Tap either side; on the keyboard the arrow
 * keys move the choice and Tab enters/leaves the group, as for any radio set.
 */
export default function ModeToggle({
  mode,
  onChange,
}: {
  mode: SendMode
  onChange: (mode: SendMode) => void
}) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([])

  function onKeyDown(event: React.KeyboardEvent) {
    const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End']
    if (!keys.includes(event.key)) return
    event.preventDefault()
    const next: SendMode =
      event.key === 'Home'
        ? 'match'
        : event.key === 'End'
          ? 'practice'
          : mode === 'match'
            ? 'practice'
            : 'match'
    onChange(next)
    buttons.current[next === 'match' ? 0 : 1]?.focus()
  }

  return (
    <div data-testid="mode-toggle-block">
      <div
        className="m-toggle"
        role="radiogroup"
        aria-label="What are you sending?"
        data-mode={mode}
        data-testid="mode-toggle"
        onKeyDown={onKeyDown}
      >
        <span className="m-toggle-thumb" aria-hidden="true" />
        {OPTIONS.map((option, index) => {
          const on = mode === option.value
          return (
            <button
              key={option.value}
              ref={(el) => {
                buttons.current[index] = el
              }}
              type="button"
              role="radio"
              aria-checked={on}
              tabIndex={on ? 0 : -1}
              data-testid={`mode-${option.value}`}
              className="m-toggle-option"
              onClick={() => onChange(option.value)}
            >
              {option.label}
            </button>
          )
        })}
      </div>
      <p
        className="mt-3 text-[14px] leading-relaxed text-[var(--color-dim)]"
        data-testid="mode-meaning"
        aria-live="polite"
      >
        {MODE_MEANING[mode]}
      </p>
    </div>
  )
}
