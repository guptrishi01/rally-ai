import { useRef, useState } from 'react'
import { formatBytes } from '../companion/types'
import type { Metadata } from './MatchForm'

interface PracticeFormProps {
  draft: Record<string, string> | null
  error: string | null
  onDraft: (draft: Record<string, string>) => void
  onSubmit: (metadata: Metadata, exports: File[], videos: File[]) => void
}

function today(): string {
  const now = new Date()
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`
}

/**
 * A wall-practice session: a date, an optional note and one video. No
 * opponent, result, score or export - it is never a match. The server's
 * own check (webapp/practice.py validate_practice_metadata) has the last
 * word, and its sentence is shown here if it refuses.
 */
export default function PracticeForm({ draft, error, onDraft, onSubmit }: PracticeFormProps) {
  const formRef = useRef<HTMLFormElement>(null)
  const [video, setVideo] = useState<File | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [consent, setConsent] = useState(false)
  const d = draft ?? {}

  function collect(): Metadata {
    const data = new FormData(formRef.current!)
    const metadata: Metadata = { kind: 'practice' }
    for (const key of ['date', 'note']) {
      const value = data.get(key)
      if (typeof value === 'string' && value.trim()) metadata[key] = value.trim()
    }
    return metadata
  }

  function saveDraft() {
    if (!formRef.current) return
    const metadata = collect()
    onDraft(Object.fromEntries(Object.entries(metadata).map(([k, v]) => [k, String(v)])))
  }

  function submit(event: React.FormEvent) {
    event.preventDefault()
    const metadata = collect()
    let local: string | null = null
    if (!metadata.date) local = 'Add the date of the session.'
    else if (!video) local = 'Add the practice video.'
    else if (video.size === 0) local = 'That video file is empty.'
    if (!local && !consent) local = 'Tick the box: only you are in the video, or anyone else agreed.'
    setProblem(local)
    if (local || !video) return
    // The laptop checks this too (webapp/submissions.py consent_refusal).
    onSubmit({ ...metadata, recording_consent: 'yes' }, [], [video])
  }

  const shown = problem ?? error

  return (
    <form
      ref={formRef}
      onSubmit={submit}
      onChange={saveDraft}
      className="space-y-7"
      noValidate
      data-testid="practice-form"
    >
      <div>
        <p className="eyebrow">Wall practice</p>
        <h1 className="m-title mt-2">Send a practice session</h1>
      </div>

      <label className="block">
        <span className="field-label">Date</span>
        <input
          type="date"
          name="date"
          required
          className="field num"
          data-testid="practice-date"
          defaultValue={d.date ?? today()}
        />
      </label>

      <label className="block">
        <span className="field-label">Note (optional)</span>
        <textarea
          name="note"
          rows={2}
          maxLength={2000}
          className="field"
          placeholder="e.g. 10 min forehands, then backhands"
          data-testid="practice-note"
          defaultValue={d.note ?? ''}
        />
      </label>

      <div className="m-filebox">
        <span className="field-label">Practice video</span>
        <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
          From your camera roll &mdash; the whole session from a fixed phone. An hour is
          fine: it goes over the Wi-Fi in pieces and picks up where it stopped.
        </p>
        <label className="btn btn-ghost mt-3 w-full">
          {video ? 'Change video' : '+ Attach video'}
          <input
            type="file"
            name="practice_video"
            data-testid="practice-video-input"
            accept="video/*"
            className="sr-only"
            onChange={(e) => setVideo(e.target.files?.[0] ?? null)}
          />
        </label>
        {video && (
          <p className="mt-2 flex justify-between gap-3 text-[14px]">
            <span className="min-w-0 truncate">{video.name}</span>
            <span className="num shrink-0 text-[13px] text-[var(--color-dim)]">
              {formatBytes(video.size)}
            </span>
          </p>
        )}
      </div>

      <p className="m-banner" data-testid="practice-frame-note">
        Only you should be in frame &mdash; practice films just the player at the wall.
      </p>

      <label className="m-consent" data-testid="practice-consent">
        <input
          type="checkbox"
          name="consent"
          checked={consent}
          onChange={(e) => setConsent(e.target.checked)}
        />
        <span>
          <strong className="font-medium">Only I am in the video</strong>, or anyone else
          filmed agreed to being recorded.
        </span>
      </label>

      {shown && (
        <p className="text-[15px]" style={{ color: 'var(--color-loss)' }} role="alert">
          {shown}
        </p>
      )}

      <button
        type="submit"
        className="btn w-full"
        data-testid="practice-upload-button"
        disabled={!consent}
      >
        Send to the laptop
      </button>
      <p className="text-[12px] leading-relaxed text-[var(--color-dim)]">
        The laptop keeps it under Wall practice and tracks it only when you press Start there.
      </p>
    </form>
  )
}
