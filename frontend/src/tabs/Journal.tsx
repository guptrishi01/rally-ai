import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { api, ApiError } from '../api'
import { begin, finish } from '../inFlight'
import type { JournalFeedback, MatchStats } from '../types'
import Panel from '../components/Panel'
import Skeleton from '../components/Skeleton'
import LoadFailure from '../components/LoadFailure'
import StickyNote from '../components/StickyNote'
import Reveal from '../components/Reveal'
import Magnetic from '../components/Magnetic'
import PracticeNotes from '../components/PracticeNotes'

/** One journal prompt: a labelled textarea with a live character count, so
 *  the three of them read as one entry with three parts. */
function Prompt({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string
  value: string
  onChange: (next: string) => void
  placeholder: string
}) {
  return (
    <label className="block">
      <div className="flex items-baseline justify-between">
        <span className="field-label">{label}</span>
        <span className="eyebrow num">{value.trim() ? `${value.trim().length}` : '—'}</span>
      </div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={4}
        placeholder={placeholder}
        className="field resize-y leading-relaxed"
      />
    </label>
  )
}

interface JournalProps {
  initialMatchId: number | null
  onMatchIdConsumed: () => void
}

export default function Journal({ initialMatchId, onMatchIdConsumed }: JournalProps) {
  const [matches, setMatches] = useState<MatchStats[] | null>(null)
  const [selectedId, setSelectedId] = useState<number | null>(null)

  const [pros, setPros] = useState('')
  const [cons, setCons] = useState('')
  const [notes, setNotes] = useState('')
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)

  const [feedback, setFeedback] = useState<JournalFeedback | null>(null)
  // Reflections in flight, per match: the ref is the guard (read at once),
  // the state its copy for rendering.
  const coachingFor = useRef<ReadonlySet<number>>(new Set())
  const [coachingIds, setCoachingIds] = useState<ReadonlySet<number>>(new Set())
  const [coachError, setCoachError] = useState<string | null>(null)

  const [loadError, setLoadError] = useState<unknown>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let live = true
    api
      .matches()
      .then((list) => {
        if (!live) return
        const byDateDesc = [...list].sort(
          (a, b) => b.date.localeCompare(a.date) || b.match_id - a.match_id,
        )
        setMatches(byDateDesc)
        if (initialMatchId !== null) {
          setSelectedId(initialMatchId)
          onMatchIdConsumed()
        } else if (byDateDesc.length > 0) {
          setSelectedId(byDateDesc[0].match_id)
        }
      })
      .catch((err: unknown) => live && setLoadError(err))
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [attempt])

  const selected = matches?.find((m) => m.match_id === selectedId) ?? null

  // Reset the form when another match is picked - not when the same match's
  // row is replaced by a save, which used to wipe "Saved" (and the reflection
  // just received) the moment it appeared.
  const formFor = useRef<number | null>(null)
  useEffect(() => {
    if (!selected || formFor.current === selected.match_id) return
    formFor.current = selected.match_id
    setPros(selected.self_assessment.pros ?? '')
    setCons(selected.self_assessment.cons ?? '')
    setNotes(selected.self_assessment.notes ?? '')
    setFeedback(null)
    setCoachError(null)
    setSaved(false)
  }, [selected])

  async function handleSave() {
    if (!selected) return
    const forMatch = selected.match_id
    setSaving(true)
    setSaveError(null)
    try {
      const updated = await api.updateJournal(forMatch, { pros, cons, notes })
      setMatches((prev) => prev?.map((m) => (m.match_id === updated.match_id ? updated : m)) ?? null)
      // Another match may have been picked while this was saving: its form
      // must not say "Saved" (or show this match's error) for it.
      if (formFor.current !== forMatch) return
      setSaved(true)
      window.setTimeout(() => setSaved(false), 2400)
    } catch (err) {
      if (formFor.current !== forMatch) return
      setSaveError(err instanceof ApiError ? err.message : 'Failed to save.')
    } finally {
      setSaving(false)
    }
  }

  async function handleCoach(force: boolean) {
    if (!selected) return
    const forMatch = selected.match_id
    // Already asked for this match and not answered yet: never pay twice.
    const started = begin(coachingFor.current, forMatch)
    if (started === null) return
    coachingFor.current = started
    setCoachingIds(started)
    setCoachError(null)
    try {
      const journalText = [pros, cons, notes].filter(Boolean).join('\n\n')
      const reply = await api.coach(forMatch, journalText, force)
      // Never show one match's reflection under another picked meanwhile.
      if (formFor.current === forMatch) setFeedback(reply)
    } catch (err) {
      if (formFor.current === forMatch) {
        setCoachError(err instanceof ApiError ? err.message : 'Failed to get a reflection.')
      }
    } finally {
      // Only this match's request is over; another match's may still be out.
      coachingFor.current = finish(coachingFor.current, forMatch)
      setCoachingIds(coachingFor.current)
    }
  }

  const coaching = selected !== null && coachingIds.has(selected.match_id)

  if (matches === null && loadError !== null) {
    return (
      <LoadFailure
        what="your matches"
        error={loadError}
        onRetry={() => {
          setLoadError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }
  if (matches === null) {
    return (
      <div className="grid gap-8 lg:grid-cols-[300px_1fr]">
        <Skeleton className="h-96" />
        <Skeleton className="h-96" />
      </div>
    )
  }

  if (matches.length === 0) {
    return (
      <>
        <div className="border-y border-[var(--color-line)] py-14 text-center">
          <p className="h2">No matches to write about yet.</p>
          <p className="lede mx-auto mt-4 text-center">
            Load one on the Overview tab and it will show up here as a card.
          </p>
        </div>
        <div className="mt-16">
          <PracticeNotes />
        </div>
      </>
    )
  }

  return (
    <div className="grid gap-10 lg:grid-cols-[300px_1fr]">
      <div>
        <div className="flex items-baseline justify-between border-t border-[var(--color-line)] pt-5">
          <span className="eyebrow">The stack</span>
          <span className="eyebrow num">{matches.length}</span>
        </div>
        <p className="mt-3 text-[13px] text-[var(--color-dim)]">
          Pick a match. Cards can be pulled out of the stack — they always spring back.
        </p>
        <div className="mt-6 space-y-4">
          {matches.map((m) => (
            <StickyNote
              key={m.match_id}
              match={m}
              selected={m.match_id === selectedId}
              onClick={() => setSelectedId(m.match_id)}
            />
          ))}
        </div>
      </div>

      {selected && (
        <AnimatePresence mode="wait">
          <motion.div
            key={selected.match_id}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-10"
          >
            <div className="border-t border-[var(--color-line)] pt-6">
              <div className="flex flex-wrap items-baseline justify-between gap-4">
                <h2 className="h2">{selected.opponent}</h2>
                <span className="eyebrow num">
                  {selected.date} &middot; {selected.result === 'W' ? 'Won' : 'Lost'}
                </span>
              </div>
            </div>

            <div className="grid gap-10 xl:grid-cols-2">
              <div className="space-y-6">
                <Prompt
                  label="What went right"
                  value={pros}
                  onChange={setPros}
                  placeholder="The serve pattern that kept working, the return position that finally stuck…"
                />
                <Prompt
                  label="What went wrong"
                  value={cons}
                  onChange={setCons}
                  placeholder="Where the points actually got away from you."
                />
                <Prompt
                  label="Other thoughts"
                  value={notes}
                  onChange={setNotes}
                  placeholder="Conditions, body, nerves, anything the tracking can't see."
                />

                {saveError && (
                  <p className="text-[14px]" style={{ color: 'var(--color-loss)' }}>
                    {saveError}
                  </p>
                )}

                <div className="flex items-center gap-4">
                  <Magnetic>
                    <button
                      className="btn"
                      onClick={handleSave}
                      disabled={saving}
                      data-testid="journal-save"
                    >
                      {saving ? 'Saving…' : 'Save entry'}
                    </button>
                  </Magnetic>
                  <AnimatePresence>
                    {saved && (
                      <motion.span
                        initial={{ opacity: 0, x: -8 }}
                        animate={{ opacity: 1, x: 0 }}
                        exit={{ opacity: 0 }}
                        className="eyebrow"
                        style={{ color: 'var(--color-win)' }}
                        data-testid="journal-saved"
                      >
                        Saved
                      </motion.span>
                    )}
                  </AnimatePresence>
                </div>
              </div>

              <Reveal>
                <Panel spotlight className="h-full p-7">
                  <div className="flex items-baseline justify-between gap-4">
                    <h3 className="h3">Reflection on this match</h3>
                    <span className="eyebrow">Claude</span>
                  </div>
                  <p className="lede mt-3 text-[14px]">
                    Grounded in this match's confirmed stats and what you just wrote — nothing
                    else. Tips and reflection, not a replacement for a real coach.
                  </p>

                  {coachError && (
                    <p className="mt-4 text-[14px]" style={{ color: 'var(--color-loss)' }}>
                      {coachError}
                    </p>
                  )}

                  <AnimatePresence mode="wait">
                    {feedback ? (
                      <motion.div
                        key="feedback"
                        initial={{ opacity: 0, y: 10 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="mt-6 whitespace-pre-line border-t border-[var(--color-line)] pt-6 text-[15px] leading-[1.7]"
                      >
                        {feedback.made_from_earlier_stats && (
                          <p
                            className="mb-3 text-[12px] text-[var(--color-dim)]"
                            data-testid="feedback-earlier-stats"
                          >
                            This reflection was made before Rally AI recorded which stats it
                            read, so it may describe earlier figures for this match.
                          </p>
                        )}
                        {feedback.feedback}
                      </motion.div>
                    ) : (
                      <motion.div key="ask" exit={{ opacity: 0 }} className="mt-6">
                        <button
                          className="btn btn-ghost"
                          onClick={() => handleCoach(false)}
                          disabled={coaching}
                        >
                          {coaching ? 'Reading the match…' : 'Get a reflection'}
                        </button>
                        <p className="mt-3 text-[12px] text-[var(--color-dim)]">
                          Uses a cached read if one exists; otherwise this spends API credit.
                        </p>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {feedback && (
                    <button
                      onClick={() => handleCoach(true)}
                      disabled={coaching}
                      className="link mt-6 text-[12px] text-[var(--color-dim)]"
                    >
                      Regenerate (spends API credit)
                    </button>
                  )}
                </Panel>
              </Reveal>
            </div>
          </motion.div>
        </AnimatePresence>
      )}

      {/* Separate from the match cards above: sessions with no match row. */}
      <div className="mt-6 lg:col-span-2">
        <PracticeNotes />
      </div>
    </div>
  )
}
