import type {
  CareerStats,
  CorrectionOp,
  EventLabel,
  LabelMatch,
  LabelState,
  PointCorrections,
  FootageJob,
  FootageStatus,
  GamesAction,
  GamesReview,
  HighlightStatus,
  MatchMedia,
  ImportResult,
  JournalFeedback,
  Landscape,
  MatchStats,
  PendingDetail,
  PracticeNote,
  ScopedMatchStats,
  SetScope,
  PointReplay,
  Placement,
  SetupCheckResult,
  ShotPoint,
  StagedMatch,
  TrackingJob,
} from './types'

export class ApiError extends Error {
  status: number
  flags?: string[]

  constructor(message: string, status: number, flags?: string[]) {
    super(message)
    this.status = status
    this.flags = flags
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  const contentType = response.headers.get('content-type') ?? ''
  const body = contentType.includes('application/json') ? await response.json() : null

  if (!response.ok) {
    throw new ApiError(body?.error ?? response.statusText, response.status, body?.flags)
  }
  return body as T
}

function json(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }
}

export interface ConfirmPointInput {
  set_number: number
  game_number: number
  point_number: number
  point_end_type: string
  point_won: boolean
  net_approach: boolean
}

export const api = {
  overview: () => request<CareerStats>('/api/overview'),

  matches: () => request<MatchStats[]>('/api/matches'),

  matchDetail: (matchId: number) => request<MatchStats>(`/api/matches/${matchId}`),

  /** One match's stats narrowed to a set, or to one game of a set. */
  scopedStats: (matchId: number, setNumber: number | null, gameNumber: number | null) => {
    const query = new URLSearchParams()
    if (setNumber !== null) query.set('set', String(setNumber))
    if (gameNumber !== null) query.set('game', String(gameNumber))
    const suffix = query.toString() ? `?${query}` : ''
    return request<ScopedMatchStats>(`/api/matches/${matchId}${suffix}`)
  },

  matchScopes: (matchId: number) => request<SetScope[]>(`/api/matches/${matchId}/scopes`),

  practiceNotes: () => request<PracticeNote[]>('/api/practice-notes'),

  addPracticeNote: (note: { date: string; notes: string; duration_minutes: number | null }) =>
    request<PracticeNote>('/api/practice-notes', json(note)),

  updatePracticeNote: (
    noteId: number,
    note: { date: string; notes: string; duration_minutes: number | null },
  ) => request<PracticeNote>(`/api/practice-notes/${noteId}`, { ...json(note), method: 'PUT' }),

  deletePracticeNote: (noteId: number) =>
    request<null>(`/api/practice-notes/${noteId}`, { method: 'DELETE' }),

  updateJournal: (matchId: number, fields: { pros: string; cons: string; notes: string }) =>
    request<MatchStats>(`/api/matches/${matchId}/journal`, { ...json(fields), method: 'PUT' }),

  coach: (matchId: number, journalText: string, force = false) =>
    request<JournalFeedback>(
      `/api/matches/${matchId}/coach`,
      json({ journal_text: journalText, force }),
    ),

  media: (matchId: number) => request<MatchMedia>(`/api/matches/${matchId}/media`),

  placement: (matchId: number) => request<Placement>(`/api/matches/${matchId}/placement`),

  /** Where a match's raw data export downloads from (a link, not a fetch). */
  exportUrl: (matchId: number, format: 'json' | 'csv') =>
    `/api/matches/${matchId}/export?format=${format}`,

  highlights: (matchId: number) => request<HighlightStatus>(`/api/matches/${matchId}/highlights`),

  startHighlights: (
    matchId: number,
    body: { selection: 'longest' | 'break_points'; count?: number; overlay: boolean },
  ) =>
    request<{ started: boolean; output: string }>(
      `/api/matches/${matchId}/highlights`,
      json(body),
    ),

  startTracking: (formData: FormData) =>
    request<TrackingJob>('/api/track', { method: 'POST', body: formData }),

  trackingJobs: () => request<TrackingJob[]>('/api/tracking'),

  /** Starts a video sent from the phone; laptop only, detector chosen here. */
  startReadyTracking: (jsonFilename: string, ballDetector: string) =>
    request<TrackingJob>(
      `/api/tracking/${encodeURIComponent(jsonFilename)}/start`,
      json({ ball_detector: ballDetector }),
    ),

  resumeTracking: (jsonFilename: string) =>
    request<TrackingJob>(`/api/tracking/${encodeURIComponent(jsonFilename)}/resume`, {
      method: 'POST',
    }),

  dismissTracking: (jsonFilename: string) =>
    request<{ dismissed: string }>(`/api/tracking/${encodeURIComponent(jsonFilename)}`, {
      method: 'DELETE',
    }),

  shotEmbeddings: () => request<ShotPoint[]>('/api/shots/embeddings'),

  landscape: (opts: { side: string; match: string | null; provisional: boolean }) => {
    const query = new URLSearchParams({ side: opts.side })
    if (opts.match) query.set('match', opts.match)
    if (opts.provisional) query.set('provisional', '1')
    return request<Landscape>(`/api/landscape?${query}`)
  },
  setupCheck: (formData: FormData) =>
    request<SetupCheckResult>('/api/setup-check', { method: 'POST', body: formData }),

  importMatch: (formData: FormData) =>
    request<ImportResult>('/api/import', { method: 'POST', body: formData }),

  pendingMatches: () => request<StagedMatch[]>('/api/pending'),

  pendingDetail: (jsonFilename: string) =>
    request<PendingDetail>(`/api/pending/${encodeURIComponent(jsonFilename)}`),

  suggest: (jsonFilename: string) =>
    request<PendingDetail>(`/api/pending/${encodeURIComponent(jsonFilename)}/suggest`, {
      method: 'POST',
    }),

  footageStatus: (jsonFilename: string) =>
    request<FootageStatus>(`/api/pending/${encodeURIComponent(jsonFilename)}/footage`),

  /** With no source, the full-length check exactly as before; the
   *  rallies-only path is only ever started by naming it. */
  startFootageCheck: (jsonFilename: string, source?: 'condensed_rallies') =>
    request<FootageJob>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/footage`,
      source ? json({ source }) : { method: 'POST' },
    ),

  confirmPoint: (jsonFilename: string, point: ConfirmPointInput) =>
    request<{ flags_remaining: number; games_remaining?: number }>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/confirm-point`,
      json(point),
    ),

  games: (jsonFilename: string) =>
    request<GamesReview>(`/api/pending/${encodeURIComponent(jsonFilename)}/games`),

  decideGames: (jsonFilename: string, action: GamesAction) =>
    request<GamesReview>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/games`,
      json(action),
    ),

  finalize: (jsonFilename: string) =>
    request<{ match_id: number }>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/finalize`,
      { method: 'POST' },
    ),

  /** The review modal's 3D replay of one tracked point (404 for an untracked one). */
  pointReplay: (jsonFilename: string, point: number) =>
    request<PointReplay>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/points/${point}/replay`,
    ),

  pointShots: (jsonFilename: string, point: number) =>
    request<PointCorrections>(`/api/pending/${encodeURIComponent(jsonFilename)}/shots/${point}`),

  correctShots: (
    jsonFilename: string,
    point: number,
    operations: CorrectionOp[],
    reason?: string,
  ) =>
    request<PointCorrections>(
      `/api/pending/${encodeURIComponent(jsonFilename)}/shots/${point}`,
      json({ operations, reason: reason || null, by: reviewerName() }),
    ),

  labelMatches: () => request<LabelMatch[]>('/api/label'),

  labelState: (jsonFilename: string) =>
    request<LabelState>(`/api/label/${encodeURIComponent(jsonFilename)}`),

  startLabelling: (jsonFilename: string, split?: string) =>
    request<LabelState>(
      `/api/label/${encodeURIComponent(jsonFilename)}/start`,
      json({ split: split || null }),
    ),

  saveBall: (jsonFilename: string, body: Record<string, unknown>) =>
    request<{ label: unknown }>(
      `/api/label/${encodeURIComponent(jsonFilename)}/ball`,
      json({ ...body, by: reviewerName() }),
    ),

  saveWindow: (jsonFilename: string, body: Record<string, unknown>) =>
    request<{ events: EventLabel[] }>(
      `/api/label/${encodeURIComponent(jsonFilename)}/window`,
      json({ ...body, by: reviewerName() }),
    ),

  labelReport: (jsonFilename: string) =>
    request<{ lines: string[] }>(`/api/label/${encodeURIComponent(jsonFilename)}/report`),
}

/** A decoded frame and where it sits in the video. */
export interface FrameImage {
  url: string
  pts: number
  index: number
  exact: boolean
  imageWidth: number
  sourceWidth: number
  sourceHeight: number
}

/**
 * Fetches one frame by timestamp (PTS), stepped `step` frames on. The
 * headers say which frame it really is, so labels store the decoded frame's
 * own time and number - never an assumed frame rate.
 */
export async function fetchFrame(
  jsonFilename: string,
  t: number,
  step = 0,
  width = 1280,
): Promise<FrameImage> {
  const response = await fetch(
    `/api/label/${encodeURIComponent(jsonFilename)}/frame?t=${t.toFixed(6)}&step=${step}&width=${width}`,
  )
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.error ?? response.statusText, response.status)
  }
  const blob = await response.blob()
  const header = (name: string) => Number(response.headers.get(name) ?? 'NaN')
  return {
    url: URL.createObjectURL(blob),
    pts: header('X-Frame-Pts'),
    index: header('X-Frame-Index'),
    exact: response.headers.get('X-Frame-Index-Exact') === '1',
    imageWidth: header('X-Image-Width'),
    sourceWidth: header('X-Source-Width'),
    sourceHeight: header('X-Source-Height'),
  }
}

/** The name stored on labels and corrections; remembered in this browser only. */
export function reviewerName(): string {
  try {
    return window.localStorage.getItem('rally-reviewer') ?? ''
  } catch {
    return ''
  }
}

export function setReviewerName(name: string) {
  try {
    window.localStorage.setItem('rally-reviewer', name)
  } catch {
    /* private window: the server falls back to the OS user name */
  }
}
