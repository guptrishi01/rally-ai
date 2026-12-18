export interface ServingStats {
  first_serves_total: number
  first_serves_in: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  first_serve_pct: number | null
  second_serves_total: number
  second_serves_in: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  second_serve_pct: number | null
  aces: number
  double_faults: number
  service_games_won: number
  service_games_total: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  service_hold_pct: number | null
  /** Service games cut off before they finished; in neither won nor total. */
  service_games_incomplete: number
}

export interface ReceivingStats {
  break_points_total: number
  break_points_converted: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  break_point_conversion_pct: number | null
  return_games_won: number
  return_games_total: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  return_win_pct: number | null
  /** Return games cut off before they finished; in neither won nor total. */
  return_games_incomplete: number
}

export interface PointOutcomeStats {
  total_points_played: number
  total_points_won: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  points_won_pct: number | null
  winners: number
  unforced_errors: number
  forced_errors: number
  return_winners: number
  return_errors: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  winner_to_ue_ratio: number | null
}

export interface NetStats {
  net_approaches: number
  net_points_won: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  net_success_pct: number | null
}

export interface ClutchStats {
  deuce_points_played: number
  deuces_converted: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  deuce_conversion_pct: number | null
}

export interface SelfAssessment {
  energy_rating: number | null
  mental_rating: number | null
  pros: string | null
  cons: string | null
  notes: string | null
}

export interface MatchStats {
  match_id: number
  date: string
  opponent: string
  result: 'W' | 'L'
  serving: ServingStats
  receiving: ReceivingStats
  point_outcomes: PointOutcomeStats
  net: NetStats
  clutch: ClutchStats
  self_assessment: SelfAssessment
}

export interface CareerHighlight {
  match_id: number
  date: string
  opponent: string
  value: number
  label: string
}

export interface CareerStats {
  total_matches: number
  wins: number
  losses: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  win_pct: number | null
  current_streak_result: 'W' | 'L' | null
  current_streak_count: number
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  avg_first_serve_pct: number | null
  /** null when there is nothing to divide by - shown as a dash, never 0. */
  avg_points_won_pct: number | null
  best_match_by_points_won_pct: CareerHighlight | null
  most_aces_in_a_match: CareerHighlight | null
}

/** One export and the footage paired with it by filename, as the server
 *  actually resolved it (the client-side preview is only a preview). */
export interface MatchPart {
  index: number
  export: string
  videos: string[]
}

export interface ImportResult {
  json_filename: string
  staged_label: number
  date: string
  opponent: string
  flags: string[]
  import_notes: string[]
  parts: MatchPart[]
  upload_notes: string[]
  /** Open "Games & sets" discrepancies at staging. */
  games_remaining?: number
}

/** A match staged by an earlier upload and still awaiting review. */
export interface StagedMatch {
  json_filename: string
  date: string
  opponent: string
  total_points: number
  flags_remaining: number
  /** Open "Games & sets" discrepancies; finalize waits for these too. */
  games_remaining?: number
  confirmed_by_footage: number
  /** "tracker" when staged from video by the independent tracker. */
  source: 'export' | 'tracker'
  /** Already in the database (staged before loaded_match_id existed). */
  loaded?: boolean
  /** Why a loaded file cannot be reviewed or loaded again. */
  note?: string
}

export interface FlaggedPointShot {
  shot_number: number
  player: string
  type: string
  stroke: string
  result: string
  video_time?: number | null
  /** Tracked points only: the shot's correction state. */
  id?: string
  status?: 'tracker' | 'edited' | 'added'
  changed?: string[]
  /** The tracker's own shot number, which provenance traces use. */
  trace_shot_number?: number | null
}

/** A tracked shot as the correction API returns it. */
export interface CorrectedShot {
  id: string
  row: {
    point_number: number
    shot_number: number
    player: string
    shot_type: string
    stroke: string
    result: string
    video_time: number | null
    hit_side: string | null
  }
  status: 'tracker' | 'edited' | 'added' | 'deleted'
  original: CorrectedShot['row'] | null
  changed: string[]
  delete_kind: 'false' | 'bounce' | null
}

export interface CorrectionEntry {
  seq: number
  at: string
  by: string
  action: 'edit' | 'delete' | 'add' | 'revert'
  shot: string
  kind?: string
  reason: string | null
  before: Record<string, unknown> | null
  after: Record<string, unknown> | null
}

export interface PointCorrections {
  source_point_number: number
  point_won: boolean | null
  point_end_type: string | null
  is_serving: boolean
  net_approach: boolean
  needs_review: boolean
  confirmed_by: string | null
  players: [string, string]
  strokes: string[]
  results: string[]
  shot_types: string[]
  shots: CorrectedShot[]
  history: CorrectionEntry[]
  video: { available: boolean; reason: string | null }
  winner_basis?: string
  notes?: string[]
  benchmark_labels?: number | null
}

export type CorrectionOp =
  | { op: 'edit'; shot: string; values: Record<string, string | number> }
  | { op: 'delete'; shot: string; kind: 'false' | 'bounce' }
  | { op: 'add'; values: Record<string, string | number> }
  | { op: 'revert'; shot: string }

/* ---- Benchmark labelling ---------------------------------------------- */

export interface BallPrefill {
  frame: number
  pts: number
  state: 'measured' | 'bridged' | 'none'
  x: number | null
  y: number | null
  confidence: number | null
}

export interface EventPrefill {
  kind: 'hit' | 'bounce' | 'net'
  pts: number
  hitter?: 'host' | 'guest' | null
  stroke?: string | null
  result?: 'in' | 'out' | 'net' | null
  tracker_ref?: string
}

export interface PointPrefill {
  real: boolean
  start: number
  end: number
  server: 'host' | 'guest' | null
  side: 'deuce' | 'ad' | null
  host_won: boolean | null
  attempts: number | null
  call?: string | null
}

export interface EventLabel extends EventPrefill {
  real?: boolean
  really?: 'none' | 'bounce' | 'hit' | 'net' | null
  uncertain?: boolean
  frame?: number | null
  prefill_index?: number
  changed?: boolean
  source?: string
}

export interface PointLabel {
  real: boolean
  start?: number | null
  end?: number | null
  server?: 'host' | 'guest' | null
  side?: 'deuce' | 'ad' | null
  host_won?: boolean | null
  attempts?: number | null
  uncertain?: boolean
  note?: string | null
}

/** A ball label's finer state; mirrors `tracking.benchmark.VISIBILITY_TIERS`. */
export type VisibilityTier = 'visible' | 'partly_hidden' | 'hidden' | 'absent'

export interface LabelSample {
  id: string
  kind: 'ball_frame' | 'rally' | 'gap'
  pts?: number
  frame?: number | null
  start?: number
  end?: number
  point_number?: number | null
  stratum: Record<string, string>
  prefill: { ball?: BallPrefill | null; events?: EventPrefill[]; point?: PointPrefill | null }
  label:
    | null
    | {
        visibility?: 'visible' | 'not_visible'
        visibility_tier?: VisibilityTier | null
        x?: number | null
        y?: number | null
        uncertain?: boolean
        changed?: boolean
        window?: { complete: boolean }
        events?: EventLabel[]
        point?: PointLabel | null
      }
}

export interface LabelState {
  exists: boolean
  samples: LabelSample[]
  video: { available: boolean; reason: string | null; width?: number; height?: number }
  label_file: string
  match?: { key: string }
  split?: string
  progress?: Record<string, { samples: number; labelled: number } | number>
  /** A blind task: no tracker answer or stratum is sent, nothing to score here. */
  blind?: boolean
  host_name?: string
  guest_name?: string
  fps?: number
  strokes?: string[]
}

export interface LabelMatch {
  json_filename: string
  date: string
  opponent: string
  started: boolean
  split: string | null
  progress: Record<string, { samples: number; labelled: number } | number> | null
}

/** What the footage check concluded for one point. A "disagrees" verdict
 *  never overwrites anything - it is context for the human, exactly like
 *  ai_suggested_point_end_type. "not_in_footage" means the point's rally
 *  is not present in the condensed export (the structurally-missing
 *  serve/return-decided cases); the point stays flagged honestly rather
 *  than being judged against a nearby rally. */
export interface FootageCheck {
  verdict: 'agrees' | 'disagrees' | 'inconclusive' | 'not_in_footage'
  point_end_type: string
  point_won: boolean | null
  /** The reading's own word for the winner; absent on older records. */
  winner?: 'tracked' | 'opponent' | 'unclear'
  confidence: string
  reasoning: string
  at_net: string
  server_seen: string
  /** What the first reading saw; set only when a second reading exists. */
  evidence?: FootageEvidence
  /** A second reading of the same point from the stills alone, taken when
   *  the first was medium confidence. Absent on older records. */
  second_reading?: FootageReading
}

export type FootageEvidence = 'stills_and_ball_path' | 'stills'

/** One more reading of a point, from different images of the same video. */
export interface FootageReading {
  point_end_type: string
  point_won: boolean | null
  winner?: 'tracked' | 'opponent' | 'unclear'
  confidence: string
  reasoning: string
  evidence?: FootageEvidence
}

/** What a footage run did. Every coverage figure here must be shown with
 *  its denominator (`points_played`), never alone - a "20 confirmed" read
 *  without "of 123 points played" context misleads about the tool's reach. */
export interface FootageRunSummary {
  points_played: number
  /** Rallies the footage itself holds, as the uploader counted them - the
   *  ceiling on what a check can reach. Null when they did not say. */
  footage_rally_count: number | null
  checked: number
  agreed: number
  disagreed: number
  inconclusive: number
  not_in_footage: number
  failed: number
  server_mismatches: number
  input_tokens: number
  output_tokens: number
  usd: number
  notes: string[]
}

export interface FootageJob {
  state: 'running' | 'done' | 'failed'
  progress: FootageRunSummary | null
  summary: FootageRunSummary | null
  error: string | null
}

/** Whether this staged match can be checked against its footage, and what
 *  that would cost - shown before anything is spent. */
export interface FootageStatus {
  available: boolean
  reason: string | null
  eligible_points: number
  already_checked: number
  /** Denominator for every coverage figure the UI shows. */
  points_played: number
  /** Rallies the footage itself holds, as the uploader counted them. */
  footage_rally_count: number | null
  /** Points already marked as structurally absent from the condensed
   *  export - shown so "N confirmed" never reads without what is being
   *  left out. */
  not_in_footage: number
  /** What the run will be billed: 0 on the subscription backend. */
  estimate_usd: number | null
  /** The API's price for the same work - a reference, not a bill, on the subscription. */
  list_price_usd: number | null
  estimate_minutes: number | null
  backend: 'api' | 'claude-code' | null
  model: string
  job: FootageJob | null
  /** Offered only when the video is a rallies-only cut (too short for the
   *  sheet's times): rallies are found by their shots first, never by
   *  seeking the sheet's times. Null otherwise; absent from older servers. */
  condensed?: {
    available: boolean
    estimate_usd: number | null
    list_price_usd: number | null
    estimate_minutes: number | null
  } | null
}

export interface FlaggedPoint {
  set_number: number
  game_number: number
  point_number: number
  /** null for a tracked point the tracker could not call: the reviewer chooses. */
  point_end_type: string | null
  point_won: boolean | null
  net_approach: boolean
  /** Serve facts as staged (read-only in review): who served, and whether
   *  each serve was in; null when not known. */
  is_serving: boolean
  first_serve_in: boolean | null
  second_serve_in: boolean | null
  ai_suggested_point_end_type: string | null
  ai_suggestion_reasoning: string | null
  footage_check: FootageCheck | null
  /** How each tracked value was obtained; null for an imported point. */
  tracking: PointTracking | null
  shots: FlaggedPointShot[]
  /** The tracker attempt this point came from; corrections address it. */
  source_point_number?: number | null
  /** How many event corrections this point's history holds. */
  corrections?: number
}

export interface PendingDetail {
  json_filename: string
  date: string
  opponent: string
  import_notes: string[]
  /** What the uploader wrote about this import's own quirks, echoed back
   *  so it's in front of them while they confirm the flagged points. */
  reviewer_note: string | null
  /** How the tracked player looked, so a footage check can pick them out
   *  of the frame. Ends swap at changeovers, so "near"/"far" alone is not
   *  a stable way to say which player is you. */
  player_appearance: string | null
  /** Rallies in the footage, as the uploader counted them at intake. */
  footage_rally_count: number | null
  source: 'export' | 'tracker'
  /** The tracker's coverage line and counts; null for an imported match. */
  tracking: MatchTracking | null
  /** The match row this staged file became; null while under review. */
  loaded_match_id: number | null
  points: FlaggedPoint[]
  /** Open "Games & sets" discrepancies; finalize waits for these too. */
  games_remaining?: number
  /** Whether this match gets the Games & sets step (a SwingVision import). */
  games_review_applies?: boolean
}

/** One point inside a game the Games & sets step shows. The set/game/point
 *  numbers are its staged key, used by the per-point confirm. */
export interface GamePoint {
  source_point_number: number
  set_number: number
  game_number: number
  point_number: number
  server: 'host' | 'guest'
  side: string | null
  point_won: boolean | null
  point_end_type: string | null
  needs_review: boolean
  suggested_end_type: string | null
  video_time: number | null
}

export interface GameDetail {
  set_number: number
  game_number: number
  first: number
  server: 'host' | 'guest' | 'mixed'
  winner: 'host' | 'guest' | 'none' | null
  decided: boolean
  tiebreak: boolean
  last: boolean
  start_time: number | null
  part: number | null
  points: GamePoint[]
}

export interface GamesDiscrepancy {
  id: string
  kind: 'unfinished_game' | 'mixed_server' | 'set_score' | 'extra_games'
  set_number: number
  games: number[]
  message: string
  /** Only when exactly one way of giving the open games adds up to the
   *  score - offered, never applied. */
  suggestion: { winner: 'host' | 'guest'; reason: string } | null
  /** An unfinished game whose only trouble is points with no winner yet:
   *  how many. The Points step settles those, so `open` leaves it out. */
  waiting_on_points?: number
  details: GameDetail[]
}

export interface GamesDecision {
  id: number
  action: string
  by: string
  at: string
  what: string
  [key: string]: unknown
}

export interface GamesSet {
  set_number: number
  target: [number, number] | null
  counted: [number, number]
  /** Games with a known winner; `counted` adds up only these. */
  known_games: number
  /** Points whose winner is still a guess (flagged or none). */
  unreviewed_points: number
  tally: [number, number]
  accepted: 'score' | 'counted' | null
  games: {
    game_number: number
    first: number
    server: string
    winner: string | null
    decided: boolean
    tiebreak: boolean
    points: number
  }[]
}

export interface GamesReview {
  applies: boolean
  target: {
    source: 'sets_sheet' | 'entered'
    sets: { set_number: number; games_won: number; games_lost: number }[]
  } | null
  sets: GamesSet[]
  discrepancies: GamesDiscrepancy[]
  decisions: GamesDecision[]
  audit: GamesDecision[]
  not_played: number[]
  /** Discrepancies the finalize gate counts (waiting games left out). */
  open: number
  /** Unfinished games waiting only on point winners from the Points step. */
  waiting?: number
  /** Staged by Rally AI's own tracker (its sets are kept as staged). */
  tracked?: boolean
  flags_remaining: number
  /** Full-length footage only; `reason` says why not otherwise. */
  footage: { available: boolean; reason: string | null; videos: string[] }
}

export type GamesAction =
  | { action: 'game_won'; point: number; winner: 'host' | 'guest' | 'none'; via?: 'suggestion' }
  | { action: 'not_played'; point: number }
  | { action: 'merge'; before: number }
  | { action: 'split'; before: number }
  | { action: 'accept_set'; set_number: number; use: 'score' | 'counted' }
  | { action: 'undo'; decision: number }

/** How one stored field of a tracked shot was obtained. A `guess` is a value
 *  inferred from context with no evidence of its own. */
export interface FieldProvenance {
  field: string
  label: string
  provenance: 'measured' | 'interpolated' | 'inferred' | 'user_entered'
  confidence: number | null
  guess: boolean
}

export interface ShotProvenance {
  /** "folded_fault" for a first-serve fault folded into this point. */
  part: 'point' | 'folded_fault'
  shot_number: number
  tracked: boolean
  confidence: number
  fields: FieldProvenance[]
  notes: string[]
}

export interface PointTracking {
  kind: string
  confidence: number
  reasons: string[]
  server_side: string | null
  second_serve: boolean
  folded_fault: boolean
  /** How the point's ending is known; absent for matches staged before it existed. */
  ending?: {
    known: 'seen' | 'not_arrived' | 'estimated' | 'rules' | 'unseen'
    note: string
    /** Only a confident call is staged as the point's winner. */
    call?: 'confident' | 'suggestion' | 'unknown'
    /** The called or suggested winner (did the tracked player win); null when unknown. */
    host_won?: boolean | null
    basis?: string
    reason?: string
    /** Legal readings its game has left; null when not enumerated. */
    readings?: number | null
  } | null
  shots: ShotProvenance[]
}

/** The camera position's score and what it makes weak (calibrate.setup_advice). */
export interface CameraSetup {
  score: number
  rating: 'good' | 'fair' | 'poor'
  headline: string
  consequences: string[]
  reshoot: boolean
  far_depth_m_per_px: number
}

/** Whether a ball model retrained on footage like this is suggested. Informational. */
export interface RetrainingSuggestion {
  recommended: boolean
  note: string | null
  conditions: string[]
  weak_tracking: boolean
  informational: true
}

export interface MatchTracking {
  notes: string[]
  shots: number | null
  tracked_shots: number | null
  guessed_results: number | null
  guessed_strokes: number | null
  inferred_serves: number | null
  models: Record<string, unknown>
  video: string | null
  range: [number, number] | null
  setup: CameraSetup | null
  retraining: RetrainingSuggestion | null
}

/** The tracker's own latest progress report (TrackingProgress). */
export interface TrackingProgress {
  stage: string
  chunks_total: number
  chunks_done: number
  chunks_resumed: number
  video_seconds: number
  video_seconds_done: number
  elapsed_seconds: number
  eta_seconds: number | null
  seconds_per_video_minute: number | null
  message: string
}

/** A video being tracked in its own process, keyed on the staged file it
 *  will produce. */
export interface TrackingJob {
  json_filename: string
  date: string
  opponent: string
  video: string
  started_at: number | null
  /** 0 for a job prepared from the phone and not yet started. */
  launches: number
  /** 'ready': sent from the phone, waiting for Start on the laptop. */
  /** 'staged_elsewhere': finished, but staged under the name in `staged_as`. */
  state: 'ready' | 'running' | 'staged' | 'staged_elsewhere' | 'failed' | 'interrupted'
  /** The file the tracker actually staged the match as, when not `json_filename`. */
  staged_as?: string | null
  alive: boolean
  error: string | null
  /** Whether Resume would take this job: stopped, and the tracker's log does
   *  not say another run cannot help. */
  resumable: boolean
  /** The tracker's own line saying why another run cannot help and what to
   *  do instead (no court found, a model file missing), else null. */
  resume_advice: string | null
  progress: TrackingProgress | null
  /** The database id once the staged match has been finalized, else null. */
  loaded_match_id: number | null
  /** Where a prepared job came from ("phone"), else null. */
  prepared_by?: string | null
}

/** One bounce, already turned to face the hitter's way (hitter at the
 *  bottom, net at y = 11.885 m). */
export interface Bounce {
  x: number
  y: number
  by: 'me' | 'opponent'
  kind: 'serve' | 'rally'
  result: string
  stroke: string
  point_number: number
  shot_number: number
  rotated: boolean
  provenance: string | null
}

export interface Placement {
  match_id: number
  available: boolean
  reason: string | null
  source: 'export' | 'tracker' | null
  shots: number
  with_bounce: number
  provenance: Record<string, number>
  bounces: Bounce[]
}

export interface JournalFeedback {
  match_id: number
  generated_at: string
  model: string
  journal_text: string
  feedback: string
  /** Saved before Rally AI recorded which stats a reflection read. */
  made_from_earlier_stats?: boolean
}

export const POINT_END_TYPES = [
  'winner',
  'unforced_error',
  'forced_error',
  'ace',
  'double_fault',
  'return_winner',
  'return_error',
] as const

export type PointEndType = (typeof POINT_END_TYPES)[number]

export const WINNING_END_TYPES: ReadonlySet<string> = new Set(['ace', 'winner', 'return_winner'])

export interface ShotPoint {
  match_id: number
  point_won: boolean
  shot_type: string
  stroke: string
  result: string
  x: number
  y: number
  z: number
}

/** One rendered highlight reel or overlay clip, read from its manifest. */
export interface RenderedReel {
  output: string
  url: string
  kind: 'clip' | 'reel'
  overlay: boolean
  resolution: string
  duration_seconds: number
  video_codec: string
  size_bytes: number
  generated_at: string
  notes: string[]
  decode_errors: string[]
  segments: { kind: string; point_id: string | null; method: string }[]
}

/** How far a reel render has got. */
export interface RenderProgress {
  stage: string
  segment: number
  segments: number
  frames_done: number
  frames_total: number
  message: string
}

/** A finalized match's footage for Film Review. A tracked match lists the
 *  one recording it was tracked from; `reason` says why when there is none
 *  (nothing uploaded, or the recording is no longer on disk). */
export interface MatchMedia {
  videos: string[]
  reason: string | null
}

/** A match's reels, whether a new one can be made (and why not), and the
 *  render in progress. */
export interface HighlightStatus {
  renders: RenderedReel[]
  available: boolean
  reason: string | null
  job: {
    state: 'running' | 'done' | 'failed'
    progress: RenderProgress | null
    summary: RenderedReel | null
    error: string | null
  } | null
}

/** shot_map.landscape - see its module docstring for the method. */
export interface LandscapeRate {
  wins: number
  n: number
  rate: number | null
  low: number
  high: number
}

export type WinnerStatus = 'confirmed' | 'unconfirmed' | 'unknown'

export interface LandscapePattern {
  key: string
  kind: 'pattern' | 'region'
  name: string
  description: string[]
  points: number
  rate: LandscapeRate
  verdict: 'stronger' | 'weaker' | 'unclear' | 'too_few'
  tip: string
}

export interface LandscapePoint {
  match: string
  set: number
  game: number
  point: number
  x: number
  y: number
  status: WinnerStatus
  point_won: boolean | null
  in_basis: boolean
  serving: boolean
  end_type: string | null
  rally_length: number
  region: number
  shots: string[]
  local: { rate: number; n_eff: number; low: number; high: number }
}

export interface Landscape {
  basis: 'confirmed' | 'provisional'
  disclaimer: string
  side: 'all' | 'serve' | 'return'
  match: string | null
  counts: {
    points: number
    matches: number
    basis_points: number
    basis_matches: number
    confirmed: number
    unconfirmed: number
    unknown: number
    won: number
  }
  overall: LandscapeRate | null
  axes: { explained: number; positive: string[]; negative: string[] }[]
  features: { name: string; label: string; measured: number }[]
  grid: {
    xs: number[]
    ys: number[]
    bandwidth: number[]
    rate: number[][]
    n_eff: number[][]
    low: number[][]
    high: number[][]
    certain: boolean[][]
  }
  points: LandscapePoint[]
  regions: LandscapePattern[]
  patterns: LandscapePattern[]
  strongest: LandscapePattern[]
  weakest: LandscapePattern[]
  matches: {
    key: string
    label: string
    source: 'export' | 'tracker'
    finalized: boolean
    points: number
    confirmed: number
  }[]
  notes: string[]
}

/** One adjustment from the pre-match camera check (tracking.setup_check.Advice). */
export interface SetupAdvice {
  kind: string
  severity: 'fix' | 'improve' | 'ok'
  text: string
}

/** A score expected after following advice - geometry, never measured. */
export interface SetupPrediction {
  label: string
  predicted: true
  record_size: [number, number]
  height_m: number
  lateral_m: number
  tilt_down_deg: number
  far_depth_m_per_px: number
  far_visible: boolean
  lines_share: number
  setup_score: number
}

/** POST /api/setup-check: the camera check's verdict, or why there is none. */
export interface SetupCheckResult {
  ok: boolean
  reason: string | null
  hints: string[]
  source: {
    kind: 'photo' | 'clip'
    name: string
    original_size: [number, number]
    analysed_size: [number, number]
    record_size: [number, number]
    record_fps: number | null
    assumed: boolean
    frames: number
    notes: string[]
  } | null
  score: number | null
  rating: 'good' | 'fair' | 'poor' | null
  headline: string | null
  ready: boolean
  score_parts: { far: number; fit: number; lines: number | null } | null
  quality: { far_depth_m_per_px: number; near_depth_m_per_px: number } | null
  pose: {
    height_m: number
    setback_m: number
    lateral_m: number
    tilt_down_deg: number
    yaw_deg: number
    roll_deg: number
    focal_px: number
    hfov_deg: number
  } | null
  far_baseline: {
    found: boolean | null
    sight_height_at_net_m: number
    tape_top_m: number
    clearance_cm: number
    clearance_px: number
    zone_clear_px: number
    row_fraction: number
    height_needed_m: number
    margin_m: number
  } | null
  advice: SetupAdvice[]
  predictions: SetupPrediction[]
  conditions: string[]
  limits: string[]
  /** data: URL of the annotated preview (JPEG), or null. */
  preview: string | null
  /** How the court was confirmed by reading the picture more than one way
   *  (`tracking.setup_check.Confirmation.to_dict`), or null when no reading
   *  was made. Absent from a response older than the check. */
  confirmation?: SetupConfirmation | null
}

/** `tracking.setup_check.Confirmation.to_dict`: the court compared between
 *  several readings of the same picture or clip. */
export interface SetupConfirmation {
  /** "samplings" (a clip's frames blended, then subsets) or
   *  "perturbations" (a photo, or too few frames: scaled, cropped). */
  method: 'samplings' | 'perturbations'
  /** Every reading, in order. */
  tried: string[]
  /** The readings that put the court where the reported one is. */
  agreeing: string[]
  /** Readings that put it somewhere else, and how far (pixels) from it. */
  elsewhere: { reading: string; px: number }[]
  /** Readings that found no court, and why. */
  abstained: { reading: string; reason: string }[]
  /** Readings that must agree. */
  needed: number
  /** At least `needed` agree and none disagree. */
  confirmed: boolean
  /** One plain sentence for the person checking. */
  note: string
}

/** Provenance styles in the point replay: the highlight overlays' one rule,
 *  plus a reviewer's own correction. */
export type ReplayProvenance = 'measured' | 'interpolated' | 'inferred' | 'user_entered'

/** One tagged value of a replayed shot (`tracking.point_replay._value`). */
export interface ReplayValue<T = unknown> {
  value: T | null
  /** null: the tracker did not tag it (older or synthetic blocks). */
  provenance: ReplayProvenance | null
  confidence: number | null
  source: string | null
  /** The tracker named it a guess from context, whatever its tag. */
  guess: boolean
}

export interface ReplayPosition {
  xy: [number, number]
  provenance: ReplayProvenance
  confidence: number | null
}

export interface ReplayLanding {
  /** Mean landing of the refits; null when none could be estimated. */
  xy: [number, number] | null
  provenance: 'inferred'
  source: string | null
  ok: boolean
  reason: string | null
  sigma_m: [number, number] | null
  ellipse_95: { semi_axes_m: [number, number]; angle_rad: number } | null
  /** Caveat for the region: the fit's own spread, not a calibrated 95% region; null with no xy. */
  region_note: string | null
  contact_height_m: number | null
  flight_seconds: number | null
  speed_mps: number | null
  refits: number | null
  call: {
    value: string | null
    line: string | null
    clearance_m: number | null
    wide: boolean
    reason: string | null
  }
  target: string | null
}

export interface ReplayShot {
  key: string
  part: 'point' | 'folded_fault'
  shot_number: number
  trace_shot_number: number | null
  status: 'tracker' | 'edited' | 'added'
  corrected: string[]
  time: ReplayValue<number> | null
  time_uncertainty: number | null
  player: ReplayValue<string> | null
  side: ReplayValue<string> | null
  shot_type: ReplayValue<string> | null
  stroke: ReplayValue<string> | null
  result: ReplayValue<string> | null
  /** Where the hitter's feet were tracked. */
  hit: (ReplayPosition & { guess: boolean }) | null
  contact_height: { value: number; provenance: 'inferred'; source: string | null } | null
  /** A bounce the ball tracker saw. */
  bounce: (ReplayPosition & { source: string | null }) | null
  /** An unseen landing estimated from the ball's flight (physics-v1). */
  landing: ReplayLanding | null
  flight: {
    kind: 'ground_line' | 'approximate_arc'
    points: [number, number, number][]
    provenance: ReplayProvenance
    note: string
  } | null
  notes: string[]
}

/** GET /api/pending/<file>/points/<n>/replay (`tracking.point_replay`). */
export interface PointReplay {
  available: true
  source_point_number: number
  point_number: number
  kind: string
  server: string | null
  server_side: string | null
  serve_zone: string | null
  second_serve: boolean
  folded_fault: boolean
  ending: PointTracking['ending'] | null
  host_name: string | null
  court: {
    length_m: number
    singles_width_m: number
    doubles_width_m: number
    service_line_from_net_m: number
    net_y_m: number
    net_height_centre_m: number
    net_height_post_m: number
    net_post_x_m: number
    frame: string
  }
  legend: { style: ReplayProvenance | 'unknown'; text: string }[]
  shots: ReplayShot[]
  removed: { trace_shot_number: number | null; kind: string | null }[]
  precision: {
    near_depth_m_per_px: number | null
    far_depth_m_per_px: number | null
    far_baseline_found: boolean | null
  } | null
  summary: {
    shots: number
    folded_fault_shots: number
    hit_positions: number
    bounces_seen: number
    bounces_measured: number
    landings_estimated: number
    approximate_arcs: number
    landings_unknown: number
    statement: string
  }
}

/** One game a match's stats can be narrowed to (`GET /api/matches/<id>/scopes`). */
export interface GameScope {
  game_number: number
  is_tiebreak: boolean
  is_serving: boolean
  points: number
}

/** One set of a match, with its games. */
export interface SetScope {
  set_id: number
  set_number: number
  games_won: number
  games_lost: number
  games: GameScope[]
}

/** A match's stats at match, set or game scope (`GET /api/matches/<id>?set=&game=`). */
export interface ScopedMatchStats extends MatchStats {
  scope: { set_number: number | null; game_number: number | null }
}

/** A note on a hitting session that was not recorded: no match, no stats. */
export interface PracticeNote {
  practice_note_id: number
  date: string
  notes: string
  duration_minutes: number | null
  created_at: string | null
  updated_at: string | null
}
