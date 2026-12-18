import { useEffect, useState } from 'react'
import { api, fetchFrame, type FrameImage } from '../api'
import type { CorrectedShot, CorrectionOp, PointCorrections } from '../types'

interface ShotCorrectionsProps {
  jsonFilename: string
  sourcePointNumber: number
  /** Called with the point as regenerated after every save. */
  onChanged: (view: PointCorrections) => void
}

type Draft = { video_time: string; player: string; stroke: string; result: string; kind: string }

const KINDS = [
  { value: 'hit', label: 'hit' },
  { value: 'bounce', label: 'a bounce, not a hit' },
  { value: 'false', label: 'no event at all' },
]

function draftOf(shot: CorrectedShot): Draft {
  return {
    video_time: shot.row.video_time == null ? '' : shot.row.video_time.toFixed(3),
    player: shot.row.player,
    stroke: shot.row.stroke,
    result: shot.row.result,
    kind: shot.status === 'deleted' ? (shot.delete_kind ?? 'false') : 'hit',
  }
}

/**
 * Event-level corrections for one tracked point: fix a shot's time, type,
 * hitter, stroke or result, add one the tracker missed, or delete a false
 * one. The tracker's own values stay beside every change (shown as "was")
 * and every save is an audited history entry. Saving never confirms the
 * point - the "Confirm point" button below is still the only way through.
 */
export default function ShotCorrections({
  jsonFilename,
  sourcePointNumber,
  onChanged,
}: ShotCorrectionsProps) {
  const [view, setView] = useState<PointCorrections | null>(null)
  const [drafts, setDrafts] = useState<Record<string, Draft>>({})
  const [adding, setAdding] = useState<Draft | null>(null)
  const [reason, setReason] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notes, setNotes] = useState<string[]>([])
  const [preview, setPreview] = useState<{ key: string; frame: FrameImage } | null>(null)

  function load(next: PointCorrections) {
    setView(next)
    setDrafts(Object.fromEntries(next.shots.map((s) => [s.id, draftOf(s)])))
  }

  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let live = true
    api
      .pointShots(jsonFilename, sourcePointNumber)
      .then((next) => live && load(next))
      .catch((err) => live && setError(err instanceof Error ? err.message : 'Could not load shots.'))
    return () => {
      live = false
    }
  }, [jsonFilename, sourcePointNumber, attempt])

  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview.frame.url)
  }, [preview])

  if (error && !view) {
    return (
      <div className="mt-4 flex flex-wrap items-center gap-3 text-[13px]" role="alert">
        <span style={{ color: 'var(--color-loss)' }}>Could not load the shots. {error}</span>
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          data-testid="shots-load-retry"
          onClick={() => {
            setError(null)
            setAttempt((n) => n + 1)
          }}
        >
          Try again
        </button>
      </div>
    )
  }
  if (!view) return <p className="eyebrow mt-4">Loading shots…</p>

  const [host, guest] = view.players

  function operations(): CorrectionOp[] {
    const ops: CorrectionOp[] = []
    for (const shot of view!.shots) {
      const draft = drafts[shot.id]
      if (!draft) continue
      const before = draftOf(shot)
      if (draft.kind !== before.kind) {
        if (draft.kind === 'hit') {
          ops.push({ op: 'revert', shot: shot.id })
          continue
        }
        ops.push({ op: 'delete', shot: shot.id, kind: draft.kind as 'false' | 'bounce' })
        continue
      }
      if (draft.kind !== 'hit') continue
      const values: Record<string, string | number> = {}
      if (draft.video_time !== before.video_time && draft.video_time !== '')
        values.video_time = Number(draft.video_time)
      for (const name of ['player', 'stroke', 'result'] as const) {
        if (draft[name] !== before[name]) values[name] = draft[name]
      }
      if (Object.keys(values).length) ops.push({ op: 'edit', shot: shot.id, values })
    }
    if (adding && adding.video_time !== '') {
      ops.push({
        op: 'add',
        values: {
          video_time: Number(adding.video_time),
          player: adding.player,
          stroke: adding.stroke,
          result: adding.result,
        },
      })
    }
    return ops
  }

  async function save(ops: CorrectionOp[]) {
    if (!ops.length) return
    setSaving(true)
    setError(null)
    try {
      const next = await api.correctShots(jsonFilename, sourcePointNumber, ops, reason)
      load(next)
      setAdding(null)
      setReason('')
      setNotes(next.notes ?? [])
      onChanged(next)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save the corrections.')
    } finally {
      setSaving(false)
    }
  }

  async function showFrame(key: string, t: number, step = 0) {
    try {
      const frame = await fetchFrame(jsonFilename, t, step, 960)
      setPreview((old) => {
        if (old) URL.revokeObjectURL(old.frame.url)
        return { key, frame }
      })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not show the frame.')
    }
  }

  function setDraft(id: string, patch: Partial<Draft>) {
    setDrafts((prev) => ({ ...prev, [id]: { ...prev[id], ...patch } }))
  }

  const pending = operations()
  const select = 'field !py-1 !text-[13px]'

  return (
    <div className="panel-sunk mt-5 p-4" data-testid="shot-corrections">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <p className="eyebrow">Fix the tracker&rsquo;s shots</p>
        <p className="text-[12px] text-[var(--color-dim)]">
          The tracker&rsquo;s own output is kept; every change is logged.
        </p>
      </div>

      <div className="mt-3 overflow-x-auto">
        <table className="w-full border-collapse text-left text-[13px]">
          <thead>
            <tr className="border-b border-[var(--color-line)]">
              {['#', 'Time (s)', 'What it was', 'Hitter', 'Stroke', 'Result', ''].map((h) => (
                <th key={h} className="eyebrow py-2 pr-3 font-normal">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {view.shots.map((shot) => {
              const draft = drafts[shot.id] ?? draftOf(shot)
              const gone = draft.kind !== 'hit'
              const was = shot.original
              return (
                <tr
                  key={shot.id}
                  className="border-b border-[var(--color-line)] align-top"
                  data-testid={`shot-row-${shot.id}`}
                  style={{ opacity: gone ? 0.55 : 1 }}
                >
                  <td className="num py-2 pr-3 text-[var(--color-dim)]">
                    {shot.status === 'deleted' ? '–' : shot.row.shot_number}
                    {shot.status !== 'tracker' && (
                      <span className="eyebrow ml-1" style={{ color: 'var(--color-accent)' }}>
                        {shot.status}
                      </span>
                    )}
                  </td>
                  <td className="py-2 pr-3">
                    <input
                      className="field num !w-[6.5rem] !py-1 !text-[13px]"
                      type="number"
                      step="0.001"
                      value={draft.video_time}
                      disabled={gone}
                      aria-label={`Time of shot ${shot.id}`}
                      onChange={(e) => setDraft(shot.id, { video_time: e.target.value })}
                    />
                    {view.video.available && draft.video_time !== '' && (
                      <button
                        className="link ml-2 text-[12px]"
                        onClick={() => showFrame(shot.id, Number(draft.video_time))}
                      >
                        frame
                      </button>
                    )}
                    {was && was.video_time !== shot.row.video_time && (
                      <p className="num mt-1 text-[11px] text-[var(--color-dim)]">
                        was {was.video_time?.toFixed(3)}
                      </p>
                    )}
                  </td>
                  <td className="py-2 pr-3">
                    <select
                      className={select}
                      value={draft.kind}
                      aria-label={`What shot ${shot.id} was`}
                      onChange={(e) => setDraft(shot.id, { kind: e.target.value })}
                    >
                      {KINDS.filter((k) => shot.status !== 'added' || k.value !== 'bounce').map(
                        (k) => (
                          <option key={k.value} value={k.value}>
                            {shot.status === 'added' && k.value === 'false' ? 'remove' : k.label}
                          </option>
                        ),
                      )}
                    </select>
                  </td>
                  {(['player', 'stroke', 'result'] as const).map((name) => {
                    const options =
                      name === 'player' ? [host, guest] : name === 'stroke' ? view.strokes : view.results
                    return (
                      <td key={name} className="py-2 pr-3">
                        <select
                          className={select}
                          value={draft[name]}
                          disabled={gone}
                          aria-label={`${name} of shot ${shot.id}`}
                          onChange={(e) => setDraft(shot.id, { [name]: e.target.value })}
                        >
                          {options.map((o) => (
                            <option key={o} value={o}>
                              {o}
                            </option>
                          ))}
                        </select>
                        {was && was[name] !== shot.row[name] && (
                          <p className="mt-1 text-[11px] text-[var(--color-dim)]">was {was[name]}</p>
                        )}
                      </td>
                    )
                  })}
                  <td className="py-2">
                    {shot.status !== 'tracker' && shot.status !== 'added' && (
                      <button
                        className="link text-[12px]"
                        disabled={saving}
                        onClick={() => save([{ op: 'revert', shot: shot.id }])}
                      >
                        undo
                      </button>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {preview && (
        <div className="mt-4" data-testid="frame-preview">
          <img
            src={preview.frame.url}
            alt={`Frame at ${preview.frame.pts.toFixed(3)} seconds`}
            className="w-full rounded-sm border border-[var(--color-line)]"
          />
          <div className="mt-2 flex flex-wrap items-center gap-2 text-[12px]">
            <span className="num">
              {preview.frame.pts.toFixed(3)} s · frame {preview.frame.index}
              {preview.frame.exact ? '' : ' (approx.)'}
            </span>
            {[-10, -1, 1, 10].map((step) => (
              <button
                key={step}
                className="btn btn-ghost btn-sm"
                onClick={() => showFrame(preview.key, preview.frame.pts, step)}
              >
                {step > 0 ? `+${step}` : step}
              </button>
            ))}
            <button
              className="btn btn-sm"
              onClick={() => {
                const t = preview.frame.pts.toFixed(3)
                if (preview.key === 'new') setAdding((a) => (a ? { ...a, video_time: t } : a))
                else setDraft(preview.key, { video_time: t })
              }}
            >
              Use this frame&rsquo;s time
            </button>
            <button className="link" onClick={() => setPreview(null)}>
              close
            </button>
          </div>
        </div>
      )}

      {adding ? (
        <div className="mt-4 flex flex-wrap items-end gap-2" data-testid="add-shot">
          <label className="text-[12px]">
            <span className="field-label">Missed shot at (s)</span>
            <input
              className="field num !w-[7rem] !py-1 !text-[13px]"
              type="number"
              step="0.001"
              value={adding.video_time}
              onChange={(e) => setAdding({ ...adding, video_time: e.target.value })}
            />
          </label>
          {(['player', 'stroke', 'result'] as const).map((name) => (
            <label key={name} className="text-[12px]">
              <span className="field-label">{name === 'player' ? 'hitter' : name}</span>
              <select
                className={select}
                value={adding[name]}
                onChange={(e) => setAdding({ ...adding, [name]: e.target.value })}
              >
                {(name === 'player' ? [host, guest] : name === 'stroke' ? view.strokes : view.results).map(
                  (o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ),
                )}
              </select>
            </label>
          ))}
          {view.video.available && adding.video_time !== '' && (
            <button className="link text-[12px]" onClick={() => showFrame('new', Number(adding.video_time))}>
              frame
            </button>
          )}
          <button className="link text-[12px]" onClick={() => setAdding(null)}>
            cancel
          </button>
        </div>
      ) : (
        <button
          className="btn btn-ghost btn-sm mt-4"
          onClick={() => {
            const last = view.shots.filter((s) => s.status !== 'deleted').at(-1)
            setAdding({
              video_time: last?.row.video_time != null ? (last.row.video_time + 0.5).toFixed(3) : '',
              player: host,
              stroke: 'Unclear',
              result: 'In',
              kind: 'hit',
            })
          }}
        >
          Add a shot the tracker missed
        </button>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-[var(--color-line)] pt-4">
        <input
          className="field min-w-[12rem] flex-1 !py-1.5 !text-[13px]"
          placeholder="Why (optional, kept in the history)"
          value={reason}
          onChange={(e) => setReason(e.target.value)}
        />
        <button className="btn btn-sm" disabled={saving || pending.length === 0} onClick={() => save(pending)}>
          {saving ? 'Saving…' : `Save ${pending.length || ''} correction${pending.length === 1 ? '' : 's'}`}
        </button>
      </div>

      {error && (
        <p className="mt-3 text-[13px]" style={{ color: 'var(--color-loss)' }}>
          {error}
        </p>
      )}
      {notes.map((note) => (
        <p key={note} className="mt-3 text-[13px] leading-relaxed" data-testid="correction-note">
          {note}
        </p>
      ))}

      {view.history.length > 0 && (
        <details className="mt-4" data-testid="correction-history">
          <summary className="eyebrow cursor-pointer">History ({view.history.length})</summary>
          <ol className="mt-2 space-y-1 text-[12px] text-[var(--color-dim)]">
            {view.history.map((entry) => (
              <li key={entry.seq} className="num">
                #{entry.seq} {entry.at.replace('T', ' ').slice(0, 19)} · {entry.by} · {entry.action}
                {entry.kind ? ` (${entry.kind})` : ''} {entry.shot}
                {entry.reason ? ` — ${entry.reason}` : ''}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  )
}
