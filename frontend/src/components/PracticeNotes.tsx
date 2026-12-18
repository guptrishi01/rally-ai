import { useEffect, useState } from 'react'
import { api, ApiError } from '../api'
import type { PracticeNote } from '../types'

interface Draft {
  date: string
  duration: string
  notes: string
}

function today(): string {
  const now = new Date()
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`
}

function emptyDraft(): Draft {
  return { date: today(), duration: '', notes: '' }
}

/** The fields the API takes; the server validates them again before writing. */
function toBody(draft: Draft) {
  const duration = draft.duration.trim()
  return {
    date: draft.date,
    notes: draft.notes,
    duration_minutes: duration === '' ? null : Number(duration),
  }
}

/** Says what is wrong with a draft before it is sent, or null. */
function problem(draft: Draft): string | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(draft.date)) return 'Pick the date of the session.'
  if (!draft.notes.trim()) return 'Write something in the notes.'
  const duration = draft.duration.trim()
  if (duration !== '' && !(/^\d+$/.test(duration) && Number(duration) > 0)) {
    return 'Duration is a whole number of minutes, more than zero.'
  }
  return null
}

function NoteFields({
  draft,
  onChange,
  idPrefix,
}: {
  draft: Draft
  onChange: (next: Draft) => void
  idPrefix: string
}) {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <label className="block">
          <span className="field-label">Date</span>
          <input
            type="date"
            data-testid={`${idPrefix}-date`}
            value={draft.date}
            onChange={(e) => onChange({ ...draft, date: e.target.value })}
            className="field num w-auto"
          />
        </label>
        <label className="block">
          <span className="field-label">Minutes (optional)</span>
          <input
            type="number"
            min={1}
            step={1}
            inputMode="numeric"
            data-testid={`${idPrefix}-duration`}
            value={draft.duration}
            onChange={(e) => onChange({ ...draft, duration: e.target.value })}
            className="field num w-32"
          />
        </label>
      </div>
      <label className="block">
        <span className="field-label">Notes</span>
        <textarea
          data-testid={`${idPrefix}-notes`}
          value={draft.notes}
          onChange={(e) => onChange({ ...draft, notes: e.target.value })}
          rows={3}
          placeholder="What you worked on, what clicked, what didn't."
          className="field resize-y leading-relaxed"
        />
      </label>
    </div>
  )
}

/** Notes on hitting sessions that were not recorded. No match row, no stats. */
export default function PracticeNotes() {
  const [notes, setNotes] = useState<PracticeNote[] | null>(null)
  const [draft, setDraft] = useState<Draft>(emptyDraft)
  const [editing, setEditing] = useState<{ id: number; draft: Draft } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // A failed load is said, not shown as "No practice notes yet".
  const [loadError, setLoadError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let live = true
    api
      .practiceNotes()
      .then((loaded) => live && setNotes(loaded))
      .catch((err) => live && setLoadError(err instanceof Error ? err.message : 'Failed to load.'))
    return () => {
      live = false
    }
  }, [attempt])

  async function run(work: () => Promise<void>) {
    setBusy(true)
    setError(null)
    try {
      await work()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  function sortNotes(list: PracticeNote[]) {
    return [...list].sort(
      (a, b) => b.date.localeCompare(a.date) || b.practice_note_id - a.practice_note_id,
    )
  }

  function add() {
    const wrong = problem(draft)
    if (wrong) return setError(wrong)
    void run(async () => {
      const note = await api.addPracticeNote(toBody(draft))
      setNotes((prev) => sortNotes([note, ...(prev ?? [])]))
      setDraft(emptyDraft())
    })
  }

  function save() {
    if (!editing) return
    const wrong = problem(editing.draft)
    if (wrong) return setError(wrong)
    void run(async () => {
      const note = await api.updatePracticeNote(editing.id, toBody(editing.draft))
      setNotes((prev) =>
        sortNotes((prev ?? []).map((n) => (n.practice_note_id === note.practice_note_id ? note : n))),
      )
      setEditing(null)
    })
  }

  function remove(id: number) {
    void run(async () => {
      await api.deletePracticeNote(id)
      setNotes((prev) => (prev ?? []).filter((n) => n.practice_note_id !== id))
      if (editing?.id === id) setEditing(null)
    })
  }

  return (
    <section data-testid="practice-notes-section" className="border-t border-[var(--color-line)] pt-6">
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <h2 className="h2">Practice notes</h2>
        <span className="eyebrow num">{notes ? notes.length : '—'}</span>
      </div>
      <p className="lede mt-4 text-[15px]">
        For hitting sessions you did not record. These are notes only: no match is created, and no
        stats, streaks or charts come from them.
      </p>

      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <p className="eyebrow">Add a session</p>
          <div className="mt-4">
            <NoteFields draft={draft} onChange={setDraft} idPrefix="practice" />
          </div>
          <button
            data-testid="practice-add"
            className="btn mt-5"
            onClick={add}
            disabled={busy}
          >
            {busy && !editing ? 'Saving…' : 'Add note'}
          </button>
          {error && (
            <p
              data-testid="practice-error"
              className="mt-4 text-[14px]"
              style={{ color: 'var(--color-loss)' }}
            >
              {error}
            </p>
          )}
        </div>

        <div className="space-y-4" data-testid="practice-list">
          {notes === null ? (
            loadError ? (
              <div className="flex flex-wrap items-center gap-3 text-[14px]" role="alert">
                <span className="text-[var(--color-dim)]">
                  Could not load your practice notes. {loadError}
                </span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  data-testid="practice-notes-retry"
                  onClick={() => {
                    setLoadError(null)
                    setAttempt((n) => n + 1)
                  }}
                >
                  Try again
                </button>
              </div>
            ) : null
          ) : notes.length === 0 ? (
            <p className="text-[14px] text-[var(--color-dim)]">No practice notes yet.</p>
          ) : (
            notes.map((note) =>
              editing?.id === note.practice_note_id ? (
                <div key={note.practice_note_id} className="panel-sunk p-5">
                  <NoteFields
                    draft={editing.draft}
                    onChange={(next) => setEditing({ id: note.practice_note_id, draft: next })}
                    idPrefix="practice-edit"
                  />
                  <div className="mt-4 flex items-center gap-4">
                    <button
                      data-testid="practice-save"
                      className="btn"
                      onClick={save}
                      disabled={busy}
                    >
                      Save
                    </button>
                    <button className="link text-[13px]" onClick={() => setEditing(null)}>
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <article
                  key={note.practice_note_id}
                  data-testid="practice-note"
                  className="panel-sunk p-5"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-3">
                    <span className="eyebrow num">
                      {note.date}
                      {note.duration_minutes !== null && ` · ${note.duration_minutes} min`}
                    </span>
                    <span className="flex gap-4">
                      <button
                        className="link text-[13px]"
                        onClick={() =>
                          setEditing({
                            id: note.practice_note_id,
                            draft: {
                              date: note.date,
                              duration:
                                note.duration_minutes === null ? '' : String(note.duration_minutes),
                              notes: note.notes,
                            },
                          })
                        }
                      >
                        Edit
                      </button>
                      <button
                        className="link text-[13px]"
                        onClick={() => remove(note.practice_note_id)}
                        disabled={busy}
                      >
                        Delete
                      </button>
                    </span>
                  </div>
                  <p className="mt-3 whitespace-pre-line break-words text-[15px] leading-relaxed">
                    {note.notes}
                  </p>
                </article>
              ),
            )
          )}
        </div>
      </div>
    </section>
  )
}
