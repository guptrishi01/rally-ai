import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { api, ApiError } from '../api'
import type { CareerStats, ImportResult, PendingDetail, StagedMatch } from '../types'
import Panel from '../components/Panel'
import StatTile from '../components/StatTile'
import Skeleton from '../components/Skeleton'
import LoadFailure from '../components/LoadFailure'
import ReviewModal from '../components/ReviewModal'
import TennisBallProgress from '../components/TennisBallProgress'
import Reveal from '../components/Reveal'
import Magnetic from '../components/Magnetic'
import Marquee from '../components/Marquee'
import Dropzone from '../components/Dropzone'
import PartPairing from '../components/PartPairing'
import TrackingJobs from '../components/TrackingJobs'
import { TRACK_DETECTORS, TRACK_TIME_CAVEAT } from '../trackDetectors'
import SetupCheck from '../components/SetupCheck'
import PhoneCompanion from '../components/PhoneCompanion'
import PracticeInbox from '../components/PracticeInbox'

type Phase = 'idle' | 'uploading' | 'reviewing' | 'ready' | 'finalizing' | 'done'
/** Where the shots come from: a SwingVision export, or the tracker reading the video. */
type Mode = 'export' | 'track'

interface OverviewProps {
  onMatchFinalized: (matchId: number) => void
}

/** A numbered rule + title, the section opener used down the whole page. */
function SectionHead({ index, title, lede }: { index: string; title: string; lede?: string }) {
  return (
    <div className="border-t border-[var(--color-line)] pt-6">
      <div className="flex items-baseline justify-between gap-6">
        <h2 className="h2 max-w-[20ch]">{title}</h2>
        <span className="eyebrow num shrink-0">{index}</span>
      </div>
      {lede && <p className="lede mt-4 text-[15px]">{lede}</p>}
    </div>
  )
}

export default function Overview({ onMatchFinalized }: OverviewProps) {
  const [overview, setOverview] = useState<CareerStats | null>(null)
  const [loadingOverview, setLoadingOverview] = useState(true)
  // A failed overview is said, never shown as "Nothing on record yet".
  const [overviewError, setOverviewError] = useState<unknown>(null)

  const [phase, setPhase] = useState<Phase>('idle')
  const [importResult, setImportResult] = useState<ImportResult | null>(null)
  const [pendingDetail, setPendingDetail] = useState<PendingDetail | null>(null)
  const [finalizedMatchId, setFinalizedMatchId] = useState<number | null>(null)
  const [formError, setFormError] = useState<string | null>(null)
  // Bumped on reset: remounting the form is what clears the dropzones' own
  // filename state, which a plain form.reset() can't reach.
  const [formKey, setFormKey] = useState(0)
  // Matches staged by an earlier upload that still need reviewing - without
  // this they'd be reachable only in the browser session that staged them.
  const [staged, setStaged] = useState<StagedMatch[]>([])
  const [stagedError, setStagedError] = useState<unknown>(null)
  // Mirrors of what's currently selected in the two dropzones, purely so
  // the pairing preview can react as files are picked - the inputs
  // themselves still own the files, and FormData still reads them.
  const [exportNames, setExportNames] = useState<string[]>([])
  const [videoNames, setVideoNames] = useState<string[]>([])
  const formRef = useRef<HTMLFormElement>(null)
  const [mode, setMode] = useState<Mode>('export')
  // Bumped when a tracking job starts, so the job list fetches at once.
  const [trackingKey, setTrackingKey] = useState(0)
  const [trackingNotice, setTrackingNotice] = useState<string | null>(null)

  // The caller marks the overview as loading first (it starts out loading).
  function loadOverview() {
    return api
      .overview()
      .then((fresh) => {
        setOverview(fresh)
        setOverviewError(null)
      })
      .catch((err: unknown) => setOverviewError(err))
      .finally(() => setLoadingOverview(false))
  }

  function loadStaged() {
    return api
      .pendingMatches()
      .then((fresh) => {
        setStaged(fresh)
        setStagedError(null)
      })
      // A listing failure does not block the upload form, and it is not "no
      // staged matches": the last list stays, with the reason and a retry.
      .catch((err: unknown) => setStagedError(err))
  }

  useEffect(() => {
    loadOverview()
    loadStaged()
  }, [])

  async function resumeReview(jsonFilename: string) {
    setFormError(null)
    try {
      const detail = await api.pendingDetail(jsonFilename)
      setPendingDetail(detail)
      // A resumed review has no upload response to read from, so what the
      // staged file itself records stands in for it. The match number is
      // the one thing it cannot know (0 = unknown, and not displayed).
      setImportResult({
        json_filename: jsonFilename,
        staged_label: 0,
        date: detail.date,
        opponent: detail.opponent,
        flags: [],
        import_notes: detail.import_notes,
        parts: [],
        upload_notes: [],
      })
      // Nothing left to confirm (every point settled and the games adding
      // up before a reload): straight to Finalize, which only the 'ready'
      // phase offers.
      setPhase(
        detail.points.length === 0 && !(detail.games_remaining ?? 0) ? 'ready' : 'reviewing',
      )
    } catch (err) {
      setFormError(
        err instanceof ApiError ? err.message : 'Failed to reopen that staged match.',
      )
    }
  }

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    // Only a fresh, idle form is actually ready for a new upload - once a
    // submission is staged/reviewing/finalizing/done, any further submit
    // event on this form (e.g. a stray re-fire from the Finalize button,
    // which shares the form but is type="button") must be a no-op rather
    // than re-staging the same match a second time.
    if (phase !== 'idle') return
    if (!formRef.current) return
    const data = new FormData(formRef.current)
    if (mode === 'track') {
      await handleTrack(data)
      return
    }
    const exports = data.getAll('xlsx_files').filter((f) => f instanceof File && f.size > 0)
    if (exports.length === 0) {
      setFormError('Add at least one SwingVision .xlsx export before staging.')
      return
    }
    setFormError(null)
    setPhase('uploading')
    try {
      const result = await api.importMatch(data)
      setImportResult(result)
      if (result.flags.length > 0 || (result.games_remaining ?? 0) > 0) {
        const detail = await api.pendingDetail(result.json_filename)
        setPendingDetail(detail)
        setPhase('reviewing')
      } else {
        setPhase('ready')
      }
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : 'Failed to stage this match.')
      setPhase('idle')
    }
  }

  async function handleTrack(data: FormData) {
    const video = data.get('video_file')
    if (!(video instanceof File) || video.size === 0) {
      setFormError('Add the match video before starting tracking.')
      return
    }
    setFormError(null)
    setTrackingNotice(null)
    setPhase('uploading')
    try {
      const job = await api.startTracking(data)
      setTrackingKey((k) => k + 1)
      setFormKey((k) => k + 1)
      setVideoNames([])
      setTrackingNotice(
        `Tracking ${job.video} started in its own process. Its progress is shown above; the match appears for review when it finishes.`,
      )
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : 'Failed to start tracking.')
    } finally {
      setPhase('idle')
    }
  }

  async function handleFinalize() {
    if (phase !== 'ready' || !importResult) return
    setPhase('finalizing')
    setFormError(null)
    try {
      const { match_id } = await api.finalize(importResult.json_filename)
      setFinalizedMatchId(match_id)
      setPhase('done')
      setLoadingOverview(true)
      loadOverview()
    } catch (err) {
      setFormError(err instanceof ApiError ? err.message : 'Failed to finalize this match.')
      setPhase('ready')
    }
  }

  function resetForm() {
    setImportResult(null)
    setPendingDetail(null)
    setFinalizedMatchId(null)
    setFormError(null)
    setPhase('idle')
    loadStaged()
    setExportNames([])
    setVideoNames([])
    setFormKey((k) => k + 1)
  }

  const hasMatches = Boolean(overview && overview.total_matches > 0)

  const tickerItems =
    overview && hasMatches
      ? [
          `${overview.wins} won`,
          `${overview.losses} lost`,
          ...(overview.win_pct === null ? [] : [`${overview.win_pct}% win rate`]),
          ...(overview.avg_first_serve_pct === null
            ? []
            : [`${overview.avg_first_serve_pct}% first serves in`]),
          ...(overview.avg_points_won_pct === null
            ? []
            : [`${overview.avg_points_won_pct}% of points won`]),
          `${overview.total_matches} matches on record`,
        ]
      : []

  return (
    <div className="space-y-16">
      {loadingOverview ? (
        <div className="grid grid-cols-2 gap-6 sm:grid-cols-3 lg:grid-cols-5">
          {Array.from({ length: 5 }).map((_, i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
      ) : overviewError !== null ? (
        <LoadFailure
          what="your record"
          error={overviewError}
          onRetry={() => {
            setLoadingOverview(true)
            loadOverview()
          }}
        />
      ) : hasMatches && overview ? (
        <section className="space-y-10">
          <div className="grid grid-cols-2 gap-x-8 gap-y-10 sm:grid-cols-3 lg:grid-cols-5">
            <StatTile
              label="Record"
              value={`${overview.wins}–${overview.losses}`}
              sublabel={`${overview.total_matches} matches`}
            />
            <StatTile
              label="Win rate"
              value={overview.win_pct}
              suffix="%"
              decimals={1}
              accent={
                overview.win_pct === null ? 'ink' : overview.win_pct >= 50 ? 'good' : 'critical'
              }
              delay={0.05}
            />
            <StatTile
              label="Current streak"
              value={
                overview.current_streak_result
                  ? `${overview.current_streak_count}${overview.current_streak_result}`
                  : '—'
              }
              sublabel={
                overview.current_streak_result === 'W'
                  ? 'wins in a row'
                  : overview.current_streak_result === 'L'
                    ? 'losses in a row'
                    : undefined
              }
              accent={
                overview.current_streak_result === 'W'
                  ? 'good'
                  : overview.current_streak_result === 'L'
                    ? 'critical'
                    : 'ink'
              }
              delay={0.1}
            />
            <StatTile
              label="First serve"
              value={overview.avg_first_serve_pct}
              suffix="%"
              decimals={1}
              sublabel="all matches' serves together"
              delay={0.15}
            />
            <StatTile
              label="Points won"
              value={overview.avg_points_won_pct}
              suffix="%"
              decimals={1}
              sublabel="all matches' points together"
              delay={0.2}
            />
          </div>

          <Marquee items={tickerItems} />

          <div className="grid gap-6 sm:grid-cols-2">
            {overview.best_match_by_points_won_pct && (
              <Reveal>
                <Panel tilt spotlight className="h-full p-7">
                  <p className="eyebrow">{overview.best_match_by_points_won_pct.label}</p>
                  <p className="h2 mt-4">
                    <span className="num">{overview.best_match_by_points_won_pct.value}%</span>
                  </p>
                  <p className="mt-3 text-[15px] text-[var(--color-dim)]">
                    versus {overview.best_match_by_points_won_pct.opponent}
                    <span className="num ml-2 text-[13px]">
                      {overview.best_match_by_points_won_pct.date}
                    </span>
                  </p>
                </Panel>
              </Reveal>
            )}
            {overview.most_aces_in_a_match && (
              <Reveal delay={0.08}>
                <Panel tilt spotlight className="h-full p-7">
                  <p className="eyebrow">{overview.most_aces_in_a_match.label}</p>
                  <p className="h2 mt-4">
                    <span className="num">{overview.most_aces_in_a_match.value}</span> aces
                  </p>
                  <p className="mt-3 text-[15px] text-[var(--color-dim)]">
                    versus {overview.most_aces_in_a_match.opponent}
                    <span className="num ml-2 text-[13px]">
                      {overview.most_aces_in_a_match.date}
                    </span>
                  </p>
                </Panel>
              </Reveal>
            )}
          </div>
        </section>
      ) : (
        <Reveal>
          <div className="border-y border-[var(--color-line)] py-14 text-center">
            <p className="h2 mx-auto max-w-[18ch]">Nothing on record yet.</p>
            <p className="lede mx-auto mt-4 text-center">
              Load your first match below &mdash; a SwingVision export, or just the video for
              the tracker &mdash; and it will appear here the moment you finish confirming its
              flagged points.
            </p>
          </div>
        </Reveal>
      )}

      <TrackingJobs
        refreshKey={trackingKey}
        onReview={resumeReview}
        onStaged={loadStaged}
      />

      <PhoneCompanion onReview={resumeReview} onStaged={loadStaged} />

      <PracticeInbox />

      {stagedError !== null && (
        <div data-testid="staged-failure">
          <LoadFailure
            what={
              staged.length > 0
                ? 'the latest list of matches awaiting review (the list below may be out of date)'
                : 'the matches awaiting review'
            }
            error={stagedError}
            onRetry={() => {
              setStagedError(null)
              loadStaged()
            }}
          />
        </div>
      )}

      {staged.length > 0 && (
        <Reveal>
          <section>
            <SectionHead
              index="Awaiting review"
              title="Staged, not yet loaded"
              lede="These were uploaded but still have points to confirm. Nothing reaches your career stats until every flag is cleared."
            />
            <div className="mt-6 space-y-3">
              {staged.map((match) => (
                <div
                  key={match.json_filename}
                  className="flex flex-wrap items-baseline justify-between gap-4 border-t border-[var(--color-line)] pt-4"
                >
                  <div>
                    <p className="h3">{match.opponent || match.json_filename}</p>
                    <p className="num mt-1 text-[12px] text-[var(--color-dim)]">
                      {match.date} &middot;{' '}
                      {match.source === 'tracker' && 'tracked from video \u00b7 '}
                      {match.flags_remaining} of {match.total_points} points still flagged
                      {(match.games_remaining ?? 0) > 0 &&
                        ` · ${match.games_remaining} games/sets to check`}
                      {match.confirmed_by_footage > 0 &&
                        ` · ${match.confirmed_by_footage} confirmed by footage`}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-3">
                    {match.source === 'tracker' && (
                      <a
                        className="link text-[13px]"
                        href={`#/label/${encodeURIComponent(match.json_filename)}`}
                        data-testid={`label-${match.json_filename}`}
                      >
                        Label for the benchmark
                      </a>
                    )}
                    {match.loaded ? (
                      <p
                        className="max-w-[44ch] text-[13px] text-[var(--color-dim)]"
                        data-testid={`loaded-${match.json_filename}`}
                      >
                        {match.note}
                      </p>
                    ) : (
                      <button
                        className="btn btn-ghost btn-sm"
                        data-testid={`resume-${match.json_filename}`}
                        onClick={() => resumeReview(match.json_filename)}
                      >
                        Resume review
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </Reveal>
      )}

      <SetupCheck />

      <section id="load" className="scroll-mt-24">
        <Reveal>
          <SectionHead
            index="Step 01"
            title="Load a match"
            lede="A SwingVision export, or just the video for Rally AI's own tracker. Either way the match goes to a staging file first, never straight into your stats, and anything that wasn't certain comes back to you for a decision."
          />
        </Reveal>

        <AnimatePresence mode="wait">
          {phase === 'done' && finalizedMatchId !== null ? (
            <motion.div
              key="done"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
              className="mt-8"
            >
              <Panel className="p-8" spotlight>
                <p className="eyebrow" style={{ color: 'var(--color-win)' }}>
                  On the record
                </p>
                <p className="h2 mt-4">
                  Match <span className="num">#{finalizedMatchId}</span> is in your career stats.
                </p>
                <p className="lede mt-4 text-[15px]">
                  Write the journal entry while it's fresh — the reflection reads what you
                  wrote, not just what the tracking saw.
                </p>
                <div className="mt-7 flex flex-wrap items-center gap-3">
                  <Magnetic>
                    <button className="btn" onClick={() => onMatchFinalized(finalizedMatchId)}>
                      Write the entry
                      <span aria-hidden>&#8594;</span>
                    </button>
                  </Magnetic>
                  <button className="btn btn-ghost" onClick={resetForm}>
                    Load another
                  </button>
                </div>
              </Panel>
            </motion.div>
          ) : (
            <motion.form
              key={`form-${formKey}`}
              ref={formRef}
              onSubmit={handleSubmit}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="mt-8 space-y-9"
            >
              <div
                role="radiogroup"
                aria-label="Where the shots come from"
                className="flex flex-wrap gap-2"
              >
                {(
                  [
                    ['export', 'I have a SwingVision export'],
                    ['track', 'No export \u2014 track the video'],
                  ] as const
                ).map(([value, text]) => {
                  const on = mode === value
                  return (
                    <button
                      key={value}
                      type="button"
                      role="radio"
                      aria-checked={on}
                      data-testid={`mode-${value}`}
                      onClick={() => {
                        setMode(value)
                        setFormError(null)
                        setExportNames([])
                        setVideoNames([])
                      }}
                      className="rounded-full border px-4 py-2 text-[13px] transition-colors"
                      style={{
                        borderColor: on ? 'var(--color-accent)' : 'var(--color-line-strong)',
                        background: on
                          ? 'color-mix(in srgb, var(--color-accent) 10%, transparent)'
                          : 'transparent',
                        color: on ? 'var(--color-accent-deep)' : 'var(--color-dim)',
                      }}
                    >
                      {text}
                    </button>
                  )
                })}
              </div>

              {mode === 'track' ? (
                <>
                  <div
                    className="panel-sunk p-5 text-[13px] leading-relaxed"
                    data-testid="track-explainer"
                  >
                    <p>
                      No SwingVision export? Rally AI&rsquo;s own tracker reads the video: the
                      court, both players, the ball, every hit and bounce. It runs on this
                      computer&rsquo;s processor in its own process &mdash; hours for a full
                      match (estimates below) and about <span className="num">730 MB</span> of
                      memory &mdash; so start it and leave it running, overnight for a whole
                      match.
                    </p>
                    <p className="mt-2 text-[var(--color-dim)]">
                      Every shot it produces is a guess from pixels, labelled with what was
                      measured and what was inferred, and every point comes back to you for
                      review before it counts. Use a fixed camera that sees the whole court.
                    </p>
                  </div>
                  <Dropzone
                    name="video_file"
                    label="Match video"
                    accept="video/*"
                    onNamesChange={setVideoNames}
                    hint="Required &middot; one full recording from a fixed camera"
                  />
                  <div className="grid gap-6 sm:grid-cols-2">
                    <label>
                      <span className="field-label">Your name</span>
                      <input
                        type="text"
                        name="host_name"
                        required
                        className="field"
                        placeholder="e.g. Tamsin"
                      />
                    </label>
                    <label>
                      <span className="field-label">Opponent&rsquo;s name in the shot list</span>
                      <input
                        type="text"
                        name="guest_name"
                        className="field"
                        placeholder="Same as the opponent below"
                      />
                    </label>
                  </div>
                  <div className="grid gap-6 sm:grid-cols-3">
                    <label>
                      <span className="field-label">You started at</span>
                      <select name="host_starts" required className="field" defaultValue="near">
                        <option value="near">The near end (camera side)</option>
                        <option value="far">The far end</option>
                      </select>
                    </label>
                    <label>
                      <span className="field-label">Your hand</span>
                      <select name="host_hand" className="field" defaultValue="right">
                        <option value="right">Right-handed</option>
                        <option value="left">Left-handed</option>
                      </select>
                    </label>
                    <label>
                      <span className="field-label">Opponent&rsquo;s hand</span>
                      <select name="guest_hand" className="field" defaultValue="right">
                        <option value="right">Right-handed</option>
                        <option value="left">Left-handed</option>
                      </select>
                    </label>
                    <label>
                      <span className="field-label">Final score, if you know it</span>
                      <input
                        name="final_score"
                        className="field"
                        placeholder="7-6(2), 6-2 - your games first"
                      />
                    </label>
                    <label className="flex items-center gap-2 self-end">
                      <input type="checkbox" name="no_ad" />
                      <span className="field-label">No-ad scoring</span>
                    </label>
                  </div>
                  <fieldset data-testid="track-detector">
                    <legend className="field-label">Ball detector</legend>
                    <div className="mt-2 space-y-2">
                      {TRACK_DETECTORS.map((option) => (
                        <label key={option.value} className="flex items-start gap-2 text-[13px]">
                          <input
                            type="radio"
                            name="ball_detector"
                            value={option.value}
                            defaultChecked={option.value === 'default'}
                            className="mt-1"
                          />
                          <span>
                            <span className="font-medium">{option.label}</span>{' '}
                            <span className="num">({option.estimate})</span>
                            <span className="block text-[12px] text-[var(--color-dim)]">
                              {option.tradeoff}
                            </span>
                          </span>
                        </label>
                      ))}
                    </div>
                    <p className="mt-2 text-[12px] text-[var(--color-dim)]">
                      {TRACK_TIME_CAVEAT}
                    </p>
                  </fieldset>
                </>
              ) : (
              <div className="grid gap-6 sm:grid-cols-2">
                <Dropzone
                  name="xlsx_files"
                  label="SwingVision exports"
                  accept=".xlsx"
                  multiple
                  onNamesChange={setExportNames}
                  hint="Required &middot; one, or several for a split recording"
                />
                <Dropzone
                  name="video_files"
                  label="Match footage"
                  multiple
                  onNamesChange={setVideoNames}
                  hint="Optional &middot; name each clip after its export"
                />
              </div>
              )}

              {mode === 'export' && exportNames.length > 0 && (
                <PartPairing exports={exportNames} videos={videoNames} />
              )}

              <div className="grid gap-6 sm:grid-cols-3">
                <label>
                  <span className="field-label">Date</span>
                  <input type="date" name="date" required className="field num" />
                </label>
                <label>
                  <span className="field-label">Opponent</span>
                  <input type="text" name="opponent" required className="field" />
                </label>
                <label>
                  <span className="field-label">Result</span>
                  <select name="result" required className="field" defaultValue="W">
                    <option value="W">Win</option>
                    <option value="L">Loss</option>
                  </select>
                </label>
              </div>

              <div className="grid gap-6 sm:grid-cols-3">
                {mode === 'export' && (
                  <label className="sm:col-span-2">
                    <span className="field-label">Your name as SwingVision tracked it</span>
                    <input
                      type="text"
                      name="tracked_identity"
                      placeholder="e.g. Tamsin Vale"
                      className="field"
                    />
                  </label>
                )}
                <label>
                  <span className="field-label">Location</span>
                  <input type="text" name="location" className="field" />
                </label>
                {mode === 'export' && (
                  // Which points are break points depends on the format.
                  <label className="flex items-center gap-2">
                    <input type="checkbox" name="no_ad" />
                    <span className="field-label">No-ad scoring</span>
                  </label>
                )}
                {mode === 'export' && (
                  // What the "Games & sets" review step checks the games
                  // against, ahead of the export's own Sets sheet.
                  <label className="sm:col-span-3">
                    <span className="field-label">Final score, if you know it</span>
                    <input
                      name="final_score"
                      className="field"
                      placeholder="7-6(2), 6-2 - your games first"
                      data-testid="export-final-score"
                    />
                  </label>
                )}
              </div>

              <div className="grid gap-6 sm:grid-cols-3">
                {[1, 2, 3].map((n) => (
                  <label key={n}>
                    <span className="field-label">Served first, set {n}</span>
                    <select name={`first_server_set${n}`} defaultValue="" className="field">
                      <option value="">Not sure / N/A</option>
                      <option value="me">Me</option>
                      <option value="opponent">Opponent</option>
                    </select>
                  </label>
                ))}
              </div>

              {/* The one field that exists for the AI rather than the record:
                  whatever the reconstruction can't see for itself. It matters
                  most exactly when several exports are involved, so the
                  prompt says so and the placeholder changes to match. */}
              <label className="block">
                <div className="flex items-baseline justify-between">
                  <span className="field-label">What you were wearing</span>
                  <span className="eyebrow num">optional</span>
                </div>
                <input
                  name="player_appearance"
                  type="text"
                  className="field"
                  placeholder="e.g. grey shirt, black shorts"
                />
                <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
                  Used only to pick you out of the frame during a footage check. You swap
                  ends at changeovers, so which side of the court you are on is not a
                  stable way to say which player is you &mdash; what you wore is.
                </p>
              </label>

              {mode === 'export' && (
              <label className="block">
                <div className="flex items-baseline justify-between">
                  <span className="field-label">
                    Total rallies in the match (from the footage)
                  </span>
                  <span className="eyebrow num">optional</span>
                </div>
                <input
                  name="footage_rally_count"
                  type="number"
                  min={1}
                  step={1}
                  inputMode="numeric"
                  className="field num"
                  placeholder="e.g. 123"
                />
                <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
                  SwingVision&rsquo;s &ldquo;all rallies&rdquo; export shows this number. A
                  rallies-only video holds fewer rallies than the export has points, so
                  this is the most a footage check can ever reach &mdash; it is shown beside
                  every &ldquo;of N points played&rdquo; figure.
                </p>
              </label>
              )}

              <label className="block">
                <div className="flex items-baseline justify-between">
                  <span className="field-label">
                    Notes for the review &mdash; anything odd about this import
                  </span>
                  <span className="eyebrow num">
                    {exportNames.length > 1 ? `${exportNames.length} parts` : 'optional'}
                  </span>
                </div>
                <textarea
                  name="reviewer_note"
                  rows={3}
                  className="field resize-y leading-relaxed"
                  placeholder={
                    exportNames.length > 1
                      ? 'e.g. part 2 restarts mid-game; I switched ends between files; the last game of part 1 is repeated at the start of part 2.'
                      : 'e.g. the recording cut out at 3-2; a let was replayed but tracked as a point; I was tracked as the guest, not the host.'
                  }
                />
                <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-dim)]">
                  Read by Claude when it suggests a call on a flagged point, and shown back
                  to you during review. It never resolves a flag on its own.
                </p>
              </label>

              <div className="grid gap-6 sm:grid-cols-2">
                <label>
                  <span className="field-label">Energy rating (1&ndash;5)</span>
                  <input type="number" name="energy_rating" min={1} max={5} className="field num" />
                </label>
                <label>
                  <span className="field-label">Mental rating (1&ndash;5)</span>
                  <input type="number" name="mental_rating" min={1} max={5} className="field num" />
                </label>
              </div>

              <AnimatePresence>
                {formError && (
                  <motion.p
                    initial={{ opacity: 0, y: -6 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    className="text-[14px]"
                    style={{ color: 'var(--color-loss)' }}
                  >
                    {formError}
                  </motion.p>
                )}
              </AnimatePresence>

              {phase === 'ready' && importResult && (
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="panel-sunk p-5 text-[14px]"
                >
                  <p>
                    {importResult.staged_label > 0 ? (
                      <>
                        Staged as <span className="num">{importResult.staged_label}</span>
                      </>
                    ) : (
                      'Staged'
                    )}{' '}
                    — every flagged point is confirmed. Ready to load.
                  </p>
                  {importResult.parts.length > 1 && (
                    <p className="mt-2 text-[13px] text-[var(--color-dim)]">
                      Merged{' '}
                      <span className="num">{importResult.parts.length}</span> exports into one
                      continuous match.
                    </p>
                  )}
                  {/* What the server actually did with the filenames, and
                      anything the reconstruction wants the reader to know -
                      both informational, neither blocks finalizing. */}
                  {[...importResult.upload_notes, ...importResult.import_notes].map((note) => (
                    <p
                      key={note}
                      className="mt-2 border-t border-[var(--color-line)] pt-2 text-[12px] leading-relaxed text-[var(--color-dim)]"
                    >
                      {note}
                    </p>
                  ))}
                </motion.div>
              )}

              {trackingNotice && mode === 'track' && (
                <p className="panel-sunk p-4 text-[14px]" role="status">
                  {trackingNotice}
                </p>
              )}

              {(phase === 'finalizing' || phase === 'done') && (
                <TennisBallProgress
                  status={phase === 'finalizing' ? 'running' : 'done'}
                  label="Writing the match into your career stats…"
                />
              )}

              <div className="flex items-center gap-3 border-t border-[var(--color-line)] pt-8">
                {phase === 'ready' ? (
                  <Magnetic>
                    <button type="button" className="btn" onClick={handleFinalize}>
                      Finalize &amp; load
                      <span aria-hidden>&#8594;</span>
                    </button>
                  </Magnetic>
                ) : (
                  <Magnetic>
                    <button type="submit" className="btn" disabled={phase === 'uploading'}>
                      {phase === 'uploading'
                        ? mode === 'track'
                          ? 'Uploading the video…'
                          : 'Staging…'
                        : mode === 'track'
                          ? 'Start tracking'
                          : 'Stage this match'}
                      <span aria-hidden>&#8594;</span>
                    </button>
                  </Magnetic>
                )}
              </div>
            </motion.form>
          )}
        </AnimatePresence>
      </section>

      {phase === 'reviewing' && pendingDetail && (
        <ReviewModal
          detail={pendingDetail}
          onAllConfirmed={() => setPhase('ready')}
          onClose={() => setPhase('idle')}
        />
      )}
    </div>
  )
}
