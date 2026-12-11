import { useState } from 'react'
import { api, ApiError } from '../api'
import type { SetupAdvice, SetupCheckResult } from '../types'
import Dropzone from './Dropzone'

const SEVERITY: Record<SetupAdvice['severity'], { label: string; color: string }> = {
  fix: { label: 'Fix first', color: 'var(--color-loss)' },
  improve: { label: 'Worth doing', color: 'var(--color-accent-deep)' },
  ok: { label: 'Fine', color: 'var(--color-win)' },
}

function metres(value: number): string {
  return `${value.toFixed(2)} m`
}

/**
 * The pre-match camera check: a photo or a few seconds of video, taken where
 * the phone will record from, comes back with the tracker's own verdict and
 * what to change - before the match rather than after it.
 */
export default function SetupCheck() {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<SetupCheckResult | null>(null)

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const file = data.get('setup_file')
    if (!(file instanceof File) || !file.name) {
      setError('Add a photo or a short clip of the court first.')
      return
    }
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await api.setupCheck(data))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'The check did not run - try again.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section data-testid="setup-check">
      <div className="border-t border-[var(--color-line)] pt-6">
        <div className="flex items-baseline justify-between gap-6">
          <h2 className="h2 max-w-[20ch]">Check the camera before you record</h2>
          <span className="eyebrow num shrink-0">Before play</span>
        </div>
        <p className="lede mt-4 text-[15px]">
          Mount the phone where it will film from, take a photo or five seconds of video, and
          drop it here. The tracker measures the court the same way it will during the match
          and says what to move &mdash; so a hidden far baseline costs a minute now, not the
          whole match.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="mt-6 grid gap-5 sm:grid-cols-[1fr_auto] sm:items-end">
        <Dropzone
          name="setup_file"
          label="Photo or short clip"
          accept="image/*,video/*"
          hint="JPEG, PNG, MP4 or MOV"
        />
        <div className="flex flex-col gap-3">
          <label>
            <span className="field-label">For a photo: you will record in</span>
            <select name="record" className="field" defaultValue="1080p60">
              <option value="1080p60">1080p, 60 fps</option>
              <option value="1080p30">1080p, 30 fps</option>
              <option value="4k60">4K, 60 fps</option>
              <option value="4k30">4K, 30 fps</option>
              <option value="720p60">720p, 60 fps</option>
            </select>
          </label>
          <button type="submit" className="btn" disabled={busy} data-testid="setup-check-run">
            {busy ? 'Measuring the court…' : 'Check the setup'}
          </button>
        </div>
      </form>

      {busy && (
        <p className="mt-4 text-[13px] text-[var(--color-dim)]" aria-live="polite">
          A photo takes a few seconds; a clip about twenty, since several frames are read and
          blended so players do not hide the lines.
        </p>
      )}
      {error && (
        <p className="mt-4 text-[14px]" style={{ color: 'var(--color-loss)' }} role="alert">
          {error}
        </p>
      )}

      {result && <SetupResult result={result} />}
    </section>
  )
}

function SetupResult({ result }: { result: SetupCheckResult }) {
  if (!result.ok) {
    // A court found but not confirmed (readings in different places, or too
    // few of them) was measured, so "could not measure" would be false.
    const found = (result.confirmation?.agreeing.length ?? 0) > 0
    return (
      <div className="panel-sunk mt-6 p-5" data-testid="setup-check-abstained">
        <p className="eyebrow" style={{ color: 'var(--color-loss)' }}>
          {found ? 'Could not confirm the court' : 'Could not measure the court'}
        </p>
        <p className="mt-3 text-[15px]">{result.reason}</p>
        <ul className="mt-3 list-disc space-y-1 pl-5 text-[13px] text-[var(--color-dim)]">
          {result.hints.map((hint) => (
            <li key={hint}>{hint}</li>
          ))}
        </ul>
        {result.preview && (
          <img
            src={result.preview}
            alt="The picture that was checked"
            className="mt-4 w-full rounded-[8px] border border-[var(--color-line)]"
          />
        )}
      </div>
    )
  }

  const pose = result.pose!
  const far = result.far_baseline!
  const parts = result.score_parts!
  return (
    <div className="mt-6 space-y-6" data-testid="setup-check-result">
      <div className="grid gap-6 lg:grid-cols-[3fr_2fr]">
        <figure className="min-w-0">
          {result.preview && (
            <img
              src={result.preview}
              alt="The court as the tracker found it: found lines in green, missing lines dashed orange, the net tape's top in yellow, with a 3x close-up of the far baseline"
              className="w-full rounded-[8px] border border-[var(--color-line)]"
              data-testid="setup-check-preview"
            />
          )}
          <figcaption className="mt-2 text-[12px] text-[var(--color-dim)]">
            Green: lines found. Dashed orange: not found, placed by the fit. Yellow: the net
            tape&rsquo;s top. Inset: the far baseline against the tape, 3&times;.
          </figcaption>
        </figure>

        <div className="min-w-0">
          <p className="eyebrow">Setup score, measured</p>
          <p className="mt-2 flex items-baseline gap-3">
            <span className="num text-[44px] leading-none" data-testid="setup-check-score">
              {result.score?.toFixed(0)}
            </span>
            <span className="num text-[var(--color-dim)]">/ 100 &middot; {result.rating}</span>
          </p>
          <p className="mt-3 text-[15px]">{result.headline}</p>
          <dl className="mt-4 grid grid-cols-3 gap-3 text-[12px]">
            <div>
              <dt className="eyebrow">Far end</dt>
              <dd className="num mt-1">{(parts.far * 100).toFixed(0)}%</dd>
            </div>
            <div>
              <dt className="eyebrow">Fit</dt>
              <dd className="num mt-1">{(parts.fit * 100).toFixed(0)}%</dd>
            </div>
            <div>
              <dt className="eyebrow">Lines</dt>
              <dd className="num mt-1">
                {parts.lines === null ? '-' : `${(parts.lines * 100).toFixed(0)}%`}
              </dd>
            </div>
          </dl>
          <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-2 text-[13px]">
            <dt className="text-[var(--color-dim)]">Height</dt>
            <dd className="num">{metres(pose.height_m)}</dd>
            <dt className="text-[var(--color-dim)]">Behind the baseline</dt>
            <dd className="num">{metres(pose.setback_m)}</dd>
            <dt className="text-[var(--color-dim)]">Off centre</dt>
            <dd className="num">{pose.lateral_m >= 0 ? '+' : ''}{metres(pose.lateral_m)}</dd>
            <dt className="text-[var(--color-dim)]">Tilt / roll</dt>
            <dd className="num">
              {pose.tilt_down_deg.toFixed(1)}&deg; down / {pose.roll_deg.toFixed(1)}&deg;
            </dd>
            <dt className="text-[var(--color-dim)]">Far baseline</dt>
            <dd className="num" style={{ color: far.found ? 'var(--color-win)' : 'var(--color-loss)' }}>
              {far.found ? 'found' : 'hidden'} ({far.clearance_px >= 0 ? '+' : ''}
              {far.clearance_px.toFixed(0)} px vs tape)
            </dd>
            <dt className="text-[var(--color-dim)]">Far end, m per pixel</dt>
            <dd className="num">{result.quality?.far_depth_m_per_px.toFixed(3)}</dd>
          </dl>
        </div>
      </div>

      <div>
        <p className="eyebrow">What to change</p>
        <ul className="mt-3 space-y-3" data-testid="setup-check-advice">
          {result.advice.map((item) => (
            <li key={`${item.kind}-${item.text}`} className="flex gap-3 text-[14px]">
              <span
                className="eyebrow mt-[3px] w-[88px] shrink-0"
                style={{ color: SEVERITY[item.severity].color }}
              >
                {SEVERITY[item.severity].label}
              </span>
              <span className="min-w-0">{item.text}</span>
            </li>
          ))}
        </ul>
      </div>

      {result.predictions.length > 0 && (
        <div className="panel-sunk p-5">
          <p className="eyebrow">Predicted, not measured</p>
          <p className="mt-2 text-[13px] text-[var(--color-dim)]">
            Geometry from the recovered camera: same phone and zoom, moved and re-aimed as
            advised, assuming every line then in frame is found. Run the check again after
            moving the phone to measure it.
          </p>
          <ul className="mt-3 space-y-2 text-[13px]">
            {result.predictions.map((item) => (
              <li key={item.label} className="flex flex-wrap items-baseline justify-between gap-2">
                <span className="min-w-0">
                  {item.label}{' '}
                  <span className="num text-[var(--color-dim)]">
                    {item.record_size[0]}&times;{item.record_size[1]}
                  </span>
                </span>
                <span className="num">
                  ~{item.setup_score.toFixed(0)} &middot; far {item.far_depth_m_per_px.toFixed(2)}{' '}
                  m/px &middot; far baseline {item.far_visible ? 'visible' : 'hidden'}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <details className="text-[12px] text-[var(--color-dim)]">
        <summary className="cursor-pointer">What this check cannot know</summary>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {[...(result.source?.notes ?? []), ...result.limits].map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </details>
    </div>
  )
}
