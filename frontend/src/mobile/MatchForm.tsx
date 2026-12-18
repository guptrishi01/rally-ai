import { useRef, useState } from 'react'
import { formatBytes } from '../companion/types'
import { isExport } from './files'

/** The intake fields, named exactly as the server's validate_metadata reads them. */
export type Metadata = Record<string, string | number>

interface MatchFormProps {
  draft: Record<string, string> | null
  error: string | null
  onDraft: (draft: Record<string, string>) => void
  onSubmit: (metadata: Metadata, exports: File[], videos: File[]) => void
}

const TEXT_FIELDS = [
  'date',
  'opponent',
  'result',
  'final_score',
  'tracked_identity',
  'location',
  'player_appearance',
  'footage_rally_count',
  'reviewer_note',
  'pros',
  'cons',
  'notes',
  'energy_rating',
  'mental_rating',
  'first_server_set1',
  'first_server_set2',
  'first_server_set3',
  // The tracker's questions, asked only when no export is attached (the
  // inputs are not on the form otherwise, so nothing is sent).
  'host_name',
  'host_starts',
  'host_hand',
  'guest_hand',
]

function today(): string {
  const now = new Date()
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`
}

/**
 * Only the checks that stop an obviously unfinished form. Everything else -
 * real dates, rating ranges, the rally count - is the server's call
 * (webapp/submissions.py validate_metadata, shared with every front door),
 * and its sentence is shown here verbatim if it refuses.
 */
function localProblem(metadata: Metadata, exports: File[], videos: File[]): string | null {
  if (!metadata.date) return 'Add the match date.'
  if (!String(metadata.opponent ?? '').trim()) return "Add your opponent's name."
  if (metadata.result !== 'W' && metadata.result !== 'L') return 'Say whether you won or lost.'
  if (exports.length === 0) {
    // No export: the laptop tracks the video instead (one recording at a time).
    if (videos.length === 0) {
      return 'Add the match video for the laptop to track, or the SwingVision export (.xlsx).'
    }
    if (videos.length > 1) {
      return 'Without an export, send one video - the laptop tracks one recording at a time.'
    }
    if (videos[0].size === 0) return 'That video file is empty.'
    if (!String(metadata.host_name ?? '').trim()) {
      return 'Add your name - the tracker labels your shots with it.'
    }
    if (!metadata.host_starts) return 'Say which end you started at.'
    return null
  }
  if (exports.some((f) => !isExport(f))) return 'The export has to be the .xlsx file SwingVision saves.'
  if ([...exports].some((f) => f.size === 0)) return 'That export file is empty.'
  return null
}

function Segmented({
  name,
  options,
  defaultValue,
  label,
}: {
  name: string
  options: [string, string][]
  defaultValue?: string
  label: string
}) {
  return (
    <fieldset>
      <legend className="field-label">{label}</legend>
      <div className="m-segmented" role="radiogroup" aria-label={label}>
        {options.map(([value, text]) => (
          <label key={value}>
            <input type="radio" name={name} value={value} defaultChecked={defaultValue === value} />
            <span>{text}</span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

function FileList({ files }: { files: File[] }) {
  if (files.length === 0) return null
  return (
    <ul className="mt-2 space-y-1">
      {files.map((file) => (
        <li key={`${file.name}-${file.size}`} className="flex justify-between gap-3 text-[14px]">
          <span className="min-w-0 truncate">{file.name}</span>
          <span className="num shrink-0 text-[13px] text-[var(--color-dim)]">
            {formatBytes(file.size)}
          </span>
        </li>
      ))}
    </ul>
  )
}

export default function MatchForm({ draft, error, onDraft, onSubmit }: MatchFormProps) {
  const formRef = useRef<HTMLFormElement>(null)
  const [exports, setExports] = useState<File[]>([])
  const [videos, setVideos] = useState<File[]>([])
  const [consent, setConsent] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const d = draft ?? {}

  function collect(): Metadata {
    const data = new FormData(formRef.current!)
    const metadata: Metadata = {}
    for (const key of TEXT_FIELDS) {
      const value = data.get(key)
      if (typeof value === 'string' && value.trim()) metadata[key] = value.trim()
    }
    // A ticked box only: an unticked one is ad scoring, the server's default.
    if (data.get('no_ad') === 'on') metadata.no_ad = 'true'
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
    const local = localProblem(metadata, exports, videos)
    setProblem(local)
    if (local) return
    if (!consent) {
      setProblem('Confirm the other player agreed to being recorded.')
      return
    }
    // The laptop checks this too (webapp/submissions.py consent_refusal).
    onSubmit({ ...metadata, recording_consent: 'yes' }, exports, videos)
  }

  const shown = problem ?? error

  return (
    <form ref={formRef} onSubmit={submit} onChange={saveDraft} className="space-y-7" noValidate>
      <div>
        <p className="eyebrow">New match</p>
        <h1 className="m-title mt-2">How did it go?</h1>
      </div>

      <label className="block">
        <span className="field-label">Date</span>
        <input
          type="date"
          name="date"
          required
          className="field num"
          defaultValue={d.date ?? today()}
        />
      </label>

      <label className="block">
        <span className="field-label">Opponent</span>
        <input
          type="text"
          name="opponent"
          required
          autoComplete="off"
          className="field"
          defaultValue={d.opponent ?? ''}
        />
      </label>

      <Segmented
        name="result"
        label="Result"
        options={[
          ['W', 'Won'],
          ['L', 'Lost'],
        ]}
        defaultValue={d.result}
      />

      {/* What the laptop's "Games & sets" review step checks the games against.
          The server reads it (tracking.rules.parse_score) and its sentence is
          shown below if it cannot. */}
      <label className="block">
        <span className="field-label">Final score, if you know it</span>
        <input
          type="text"
          name="final_score"
          autoComplete="off"
          autoCapitalize="off"
          className="field num"
          placeholder="7-6(2), 6-2"
          data-testid="final-score"
          defaultValue={d.final_score ?? ''}
        />
        <span className="mt-2 block text-[12px] leading-relaxed text-[var(--color-dim)]">
          Your games first in each set; a tiebreak loser&rsquo;s points in brackets.
        </span>
      </label>

      {/* Which points are break points depends on the format. */}
      <label className="m-consent" data-testid="no-ad">
        <input type="checkbox" name="no_ad" defaultChecked={d.no_ad === 'true'} />
        <span>
          <strong className="font-medium">No-ad scoring.</strong> Tick if deuce was a single
          deciding point.
        </span>
      </label>

      <div className="grid grid-cols-1 gap-6">
        <Segmented
          name="energy_rating"
          label="Energy (1-5)"
          options={['1', '2', '3', '4', '5'].map((n) => [n, n])}
          defaultValue={d.energy_rating}
        />
        <Segmented
          name="mental_rating"
          label="Mental (1-5)"
          options={['1', '2', '3', '4', '5'].map((n) => [n, n])}
          defaultValue={d.mental_rating}
        />
      </div>

      <div className="m-filebox">
        <span className="field-label">SwingVision export</span>
        <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
          If you have one: the .xlsx file from SwingVision&rsquo;s Export, saved to Files.
          Several if the recording was split. No export? Send just the video below.
        </p>
        <label className="btn btn-ghost mt-3 w-full">
          {exports.length ? 'Change export' : '+ Attach export'}
          <input
            type="file"
            name="export_files"
            data-testid="export-input"
            accept=".xlsx,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            multiple
            className="sr-only"
            onChange={(e) => setExports(Array.from(e.target.files ?? []))}
          />
        </label>
        <FileList files={exports} />
      </div>

      <div className="m-filebox">
        <span className="field-label">Match video</span>
        <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
          From your camera roll &mdash; the full recording from a fixed camera. Optional with
          an export; without one, the laptop tracks this video.
        </p>
        <label className="btn btn-ghost mt-3 w-full">
          {videos.length ? 'Change video' : '+ Attach video'}
          <input
            type="file"
            name="video_files"
            data-testid="video-input"
            accept="video/*"
            multiple
            className="sr-only"
            onChange={(e) => setVideos(Array.from(e.target.files ?? []))}
          />
        </label>
        <FileList files={videos} />
      </div>

      {exports.length === 0 && (
        <div className="m-filebox space-y-6" data-testid="track-questions">
          <div>
            <span className="field-label">For the tracker</span>
            <p className="text-[13px] leading-relaxed text-[var(--color-dim)]">
              With no export, the laptop reads the match from the video. It waits there until
              someone presses Start, and takes hours &mdash; most of a night for a whole match.
            </p>
          </div>
          <label className="block">
            <span className="field-label">Your name</span>
            <input
              type="text"
              name="host_name"
              autoComplete="off"
              className="field"
              placeholder="e.g. Tamsin"
              data-testid="host-name"
              defaultValue={d.host_name ?? ''}
            />
          </label>
          <Segmented
            name="host_starts"
            label="You started at"
            options={[
              ['near', 'Camera end'],
              ['far', 'Far end'],
            ]}
            defaultValue={d.host_starts}
          />
          <Segmented
            name="host_hand"
            label="Your hand"
            options={[
              ['right', 'Right'],
              ['left', 'Left'],
            ]}
            defaultValue={d.host_hand ?? 'right'}
          />
          <Segmented
            name="guest_hand"
            label="Opponent's hand"
            options={[
              ['right', 'Right'],
              ['left', 'Left'],
            ]}
            defaultValue={d.guest_hand ?? 'right'}
          />
        </div>
      )}

      <details className="m-details">
        <summary>More details (optional)</summary>
        <div className="mt-5 space-y-6">
          <label className="block">
            <span className="field-label">Your name as SwingVision tracked it</span>
            <input
              type="text"
              name="tracked_identity"
              className="field"
              placeholder="e.g. Tamsin Vale"
              defaultValue={d.tracked_identity ?? ''}
            />
          </label>
          <label className="block">
            <span className="field-label">Location</span>
            <input type="text" name="location" className="field" defaultValue={d.location ?? ''} />
          </label>
          {[1, 2, 3].map((n) => (
            <label key={n} className="block">
              <span className="field-label">Served first, set {n}</span>
              <select
                name={`first_server_set${n}`}
                className="field"
                defaultValue={d[`first_server_set${n}`] ?? ''}
              >
                <option value="">Not sure / N/A</option>
                <option value="me">Me</option>
                <option value="opponent">Opponent</option>
              </select>
            </label>
          ))}
          <label className="block">
            <span className="field-label">What you were wearing</span>
            <input
              type="text"
              name="player_appearance"
              className="field"
              placeholder="e.g. grey shirt, black shorts"
              defaultValue={d.player_appearance ?? ''}
            />
            <span className="mt-2 block text-[12px] leading-relaxed text-[var(--color-dim)]">
              Picks you out of the frame in a footage check &mdash; you swap ends, your shirt
              doesn&rsquo;t.
            </span>
          </label>
          <label className="block">
            <span className="field-label">Total rallies (from the footage)</span>
            <input
              type="number"
              name="footage_rally_count"
              min={1}
              step={1}
              inputMode="numeric"
              className="field num"
              placeholder="e.g. 123"
              defaultValue={d.footage_rally_count ?? ''}
            />
          </label>
          <label className="block">
            <span className="field-label">What went well</span>
            <textarea name="pros" rows={2} className="field" defaultValue={d.pros ?? ''} />
          </label>
          <label className="block">
            <span className="field-label">What to work on</span>
            <textarea name="cons" rows={2} className="field" defaultValue={d.cons ?? ''} />
          </label>
          <label className="block">
            <span className="field-label">Notes</span>
            <textarea name="notes" rows={2} className="field" defaultValue={d.notes ?? ''} />
          </label>
          <label className="block">
            <span className="field-label">Anything odd about this recording</span>
            <textarea
              name="reviewer_note"
              rows={2}
              className="field"
              placeholder="e.g. the recording cut out at 3-2"
              defaultValue={d.reviewer_note ?? ''}
            />
          </label>
        </div>
      </details>

      <label className="m-consent" data-testid="consent">
        <input
          type="checkbox"
          name="consent"
          checked={consent}
          onChange={(e) => setConsent(e.target.checked)}
        />
        <span>
          <strong className="font-medium">The other player agreed to being recorded.</strong>{' '}
          The camera sees both sides of the court, so only send footage they said yes to.
        </span>
      </label>

      {shown && (
        <p className="text-[15px]" style={{ color: 'var(--color-loss)' }} role="alert">
          {shown}
        </p>
      )}

      <button type="submit" className="btn w-full" data-testid="upload-button" disabled={!consent}>
        Upload to the laptop
      </button>
    </form>
  )
}
