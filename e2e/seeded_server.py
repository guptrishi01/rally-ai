#!/usr/bin/env python3
"""Runs the dashboard on synthetic, deterministic data for the behaviour checks.

The behaviour suite used to drive whatever happened to be in the user's own
`data/` - which, on a fresh checkout, is nothing: the Statistics tab then
shows only its empty state, and a chart that only renders with data can
never be checked. This builds a small, fully synthetic dataset in
`e2e/output/seed/` (gitignored, rebuilt on every start) and serves it:

- two finalized matches with bounce positions - one imported from an
  export-shaped staged file, one from the tracker with provenance - so the
  placement heatmap has both kinds to draw;
- one tracked match staged and still flagged, so the review modal shows
  tracker provenance and "Unclear" strokes;
- one export-shaped match with every point confirmed but games that do not
  add up, so the review modal opens on its "Games & sets" step;
- one export-shaped match still flagged, whose first point was read twice
  by the footage check (both readings shown), with a stand-in video probed
  as a rallies-only cut, so the footage panel offers that path;
- one tracking job stopped part-way, so the progress panel and its Resume
  button render, and one whose match (the tracked Jordan match above) has
  been reviewed and finalized, so its card reads "Loaded" with no review
  button;
- drawn (not decoded) frames for the benchmark labelling tool and the
  shot-correction preview, and label files kept under the seed folder;
- `setup_court.png`, a court rendered through a known low camera (the
  tracker tests' `render_court`), for the pre-match camera check to upload;
- an export and a stand-in video under `phone/`, which the phone-companion
  check uploads through the real pairing and chunked-upload API, plus a
  second export whose staging is held back on purpose (`slow_staging`), so
  the phone's "Still staging on the laptop" wait can be seen, and
  `junk.xlsx` - not a workbook at all - so the phone's plain refusal and its
  "Start over" can be seen.

No real tracking can start from here: the launcher is a no-op stand-in,
so even pressing Resume launches nothing. The user's own data is never
read or written.

Usage:
    python e2e/seeded_server.py [--port 5055] [--seed-dir e2e/output/seed]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from swingvision_import import games_review  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.db import get_connection  # noqa: E402
from swingvision_import.load import finalize_and_load  # noqa: E402
from swingvision_import.raw import RawShotRow  # noqa: E402
from swingvision_import.records import MatchRecord, PointRecord, SetRecord  # noqa: E402
from swingvision_import.review import save_pending  # noqa: E402
from tracking.benchmark import BenchmarkConfig  # noqa: E402
from webapp.app import create_app  # noqa: E402
from webapp.config import WebAppConfig  # noqa: E402

SEED_DIR = _REPO_ROOT / "e2e" / "output" / "seed"
# Labels go under the seed folder, never the user's own label files.
BENCHMARK = BenchmarkConfig(labels_dir=SEED_DIR / "labels", ball_frames=24)
HOST = "Test Player"
GUEST = "Test Opponent"
PROVENANCES = ("measured", "measured", "measured", "interpolated", "inferred")
# A phone submission for this opponent is staged this many seconds late.
SLOW_STAGING_OPPONENT = "Casey"
SLOW_STAGING_SECONDS = 15.0
# The stand-in for a video picked from an iPhone's camera roll.
IPHONE_CLIP = "IMG_4821_Saturday_singles_full_match_back_fence_recording.MOV"
PRACTICE_CLIP = "IMG_0007.MOV"
PRACTICE_CLIP_REPICKED = "trim.4F2A9C1E-77B0-4D1A-9E2B-0C5D7A13F6E2.MOV"
UNICODE_CLIP = "壁打ち練習.MOV"
PRACTICE_CLIP_IMPOSTOR = "IMG_0099.MOV"


class _NoProcess:
    """A process that has already exited, cleanly."""

    pid = 0

    def poll(self) -> int:
        """Always finished."""
        return 0


class NoLaunch:
    """A launcher that starts nothing - this server must never track."""

    def launch(self, argv, log_path):
        """Starts nothing."""
        return _NoProcess()

    def is_alive(self, pid):
        """Nothing it 'started' is ever alive."""
        return False


def _shots(rng: random.Random, points: int) -> list[RawShotRow]:
    """Plausible rallies: serves into the boxes, rallies deep, some out."""
    shots: list[RawShotRow] = []
    for point in range(1, points + 1):
        server = HOST if (point // 4) % 2 == 0 else GUEST
        server_far = (point // 8) % 2 == 1
        length = rng.randint(1, 6)
        for number in range(1, length + 1):
            player = server if number % 2 == 1 else (GUEST if server == HOST else HOST)
            far = server_far if number % 2 == 1 else not server_far
            last = number == length
            serve = number == 1
            if serve:
                x = rng.uniform(0.2, 4.0) * (1 if point % 2 else -1)
                y = rng.uniform(13.5, 18.6)
            else:
                x = rng.uniform(-4.6, 4.6)
                y = rng.uniform(15.0, 25.2) if last else rng.uniform(16.0, 23.0)
            result = "In"
            if last and length > 1:
                result = "In" if abs(x) < 4.115 and y < 23.77 else "Out"
                if rng.random() < 0.2:
                    result, y = "Net", rng.uniform(9.0, 11.5)
            if far:  # recorded in the camera's frame; drawn from the hitter's end
                x, y = -x, 23.77 - y
            seen = rng.random() > 0.15  # some bounces are never seen at all
            # The first point's last landing is unseen, so the review
            # modal's first point has an estimated landing to replay. The
            # draw above still happens: every later value is unchanged.
            seen = seen and not (point == 1 and last)
            shots.append(
                RawShotRow(
                    point_number=point,
                    shot_number=number,
                    player=player,
                    shot_type=("first_serve" if serve else "in_play"),
                    stroke=("Serve" if serve else rng.choice(["Forehand", "Backhand", "Unclear"])),
                    result=result,
                    video_time=point * 30.0 + number,
                    hit_side="far" if far else "near",
                    bounce_x=round(x, 3) if seen else None,
                    bounce_y=round(y, 3) if seen else None,
                )
            )
    return shots


def _trace(shot: RawShotRow, rng: random.Random) -> dict:
    """A provenance trace shaped like tracking.assemble.ShotTrace.to_dict()."""
    guesses = ["result"] if shot.result != "In" else []
    fields = {
        "player": {
            "value": shot.player,
            "provenance": "measured",
            "confidence": 0.9,
            "source": "players",
        },
        "hit_side": {
            "value": shot.hit_side,
            "provenance": "measured",
            "confidence": 0.9,
            "source": None,
        },
        "shot_type": {
            "value": shot.shot_type,
            "provenance": "inferred",
            "confidence": 0.6,
            "source": "segment-v1",
        },
        "stroke": {
            "value": shot.stroke,
            "provenance": "inferred" if shot.stroke == "Unclear" else "measured",
            "confidence": None if shot.stroke == "Unclear" else 0.7,
            "source": "pose",
        },
        "result": {
            "value": shot.result,
            "provenance": "inferred" if guesses else "measured",
            "confidence": 0.3 if guesses else 0.8,
            "source": "assemble-v1",
        },
    }
    if shot.bounce_x is not None:
        fields["bounce_xy"] = {
            "value": [shot.bounce_x, shot.bounce_y],
            "provenance": rng.choice(PROVENANCES),
            "confidence": 0.6,
            "source": "ball",
        }
    if shot.stroke == "Unclear":
        guesses.append("stroke")
    # Where the hitter stood, and for a shot whose bounce was never seen a
    # physics-v1 landing estimate - derived from the shot itself, never from
    # `rng`, so every other seeded value stays exactly as it was. They feed
    # the review modal's 3D point replay.
    far = shot.hit_side == "far"
    spread = ((shot.point_number * 7 + shot.shot_number * 3) % 9 - 4) * 0.6
    fields["hit_xy"] = {
        "value": [round(-spread if far else spread, 2), 24.3 if far else -0.4],
        "provenance": "interpolated" if far else "measured",
        "confidence": None,
        "source": None,
    }
    landing = None
    if shot.bounce_x is None:
        land_x = round(spread * 0.7, 2)
        land_y = 5.2 if far else 18.6
        landing = {
            "estimate": {
                "ok": True,
                "reason": "fitted the ball's track after the hit",
                "court_xy": [land_x, land_y],
                "covariance": [[0.16, 0.03], [0.03, 0.64]],
                "sigma_m": [0.4, 0.8],
                "refits": 200,
                "net_share": 0.0,
                "unlanded_share": 0.0,
                "observations": 12,
                "span_seconds": 0.5,
                "rms_px": 2.1,
                "flight_seconds": 1.05,
                "speed_mps": 24.0,
                "contact_height_m": 0.95,
                "spin_accel": 1.2,
                "provenance": "inferred",
                "source": "physics-v1",
            },
            "call": {
                "value": None,
                "line": "baseline",
                "margin_m": 5.2,
                "sigma_m": 0.8,
                "clearance_m": 3.6,
                "wide": False,
                "in_share": 0.9,
                "out_share": 0.1,
                "net_share": 0.0,
                "reason": "not every refit agreed, so no call",
            },
            "target": "singles",
            "wide_margin_m": 1.0,
        }
        fields["landing_xy"] = {
            "value": [land_x, land_y],
            "provenance": "inferred",
            "confidence": None,
            "source": "physics-v1",
        }
    trace = {
        "point_number": shot.point_number,
        "shot_number": shot.shot_number,
        "event_index": 0,
        "pts": shot.video_time,
        "time_uncertainty": 0.04,
        "confidence": 0.7,
        "tracked": shot.stroke != "Unclear",
        "fields": fields,
        "guesses": guesses,
        "notes": ["stroke too low-confidence to name: shown as 'Unclear'"]
        if shot.stroke == "Unclear"
        else [],
    }
    if landing is not None:
        trace["landing"] = landing
    return trace


def _tracked_record(date: str, opponent: str, flagged: bool, seed: int) -> MatchRecord:
    """A tracker-staged match with a provenance trace on every shot."""
    rng = random.Random(seed)
    shots = _shots(rng, 24)
    attempts = {}
    for shot in shots:
        attempt = attempts.setdefault(
            shot.point_number,
            {
                "number": shot.point_number,
                "kind": "served",
                "start": 0.0,
                "end": 1.0,
                "server_side": shot.hit_side,
                "server": shot.player,
                "serve_zone": "deuce",
                "zone_source": "feet",
                "second_serve": False,
                "fault": False,
                "confidence": round(rng.uniform(0.4, 0.9), 2),
                "reasons": ["serve seen", "rally of plausible length"],
                "shots": [],
            },
        )
        attempt["shots"].append(_trace(shot, rng))
    points = []
    for number in sorted(attempts):
        won = rng.random() < 0.55
        points.append(
            PointRecord(
                game_number=(number - 1) // 4 + 1,
                point_number=(number - 1) % 4 + 1,
                is_serving=attempts[number]["server"] == HOST,
                point_won=won,
                point_end_type="winner" if won else "unforced_error",
                needs_review=flagged,
                source_point_number=number,
                confirmed_by=None if flagged else "human",
                tracking=attempts[number],
            )
        )
    tracked = sum(1 for a in attempts.values() for t in a["shots"] if t["tracked"])
    return MatchRecord(
        date=date,
        opponent=opponent,
        result="W",
        source_file=f"{date}_match.mp4",
        sets=[SetRecord(set_number=1, games_won=4, games_lost=2, points=points)],
        import_notes=[
            "Staged by the independent tracker from match.mp4, not from a SwingVision export: "
            "every shot is a guess from pixels, and every point needs review.",
        ],
        tracking={
            "source": "assemble-v1",
            "summary": {
                "shots": len(shots),
                "tracked_shots": tracked,
                "guesses": {"result": 9, "stroke": 7, "serve_row": 0},
            },
            "notes": [
                f"Tracked {tracked} of {len(shots)} shots with confidence (a hit seen or "
                "bridged, not inferred, at confidence 0.40 or more)."
            ],
            "attempts": list(attempts.values()),
            "settings": {"host_name": HOST, "guest_name": GUEST},
            "shots": [asdict(shot) for shot in shots],
            "models": {"ball": "classic-ball-v1", "person": "motion"},
            "video": {"name": "match.mp4"},
            "calibration": {
                "quality": {
                    "points": 11,
                    "inliers": 11,
                    "residual_px_median": 0.6,
                    "residual_px_max": 2.1,
                    "residual_m_median": 0.01,
                    "residual_m_max": 0.15,
                    "near_depth_m_per_px": 0.014,
                    "far_depth_m_per_px": 0.28,
                    "far_lateral_m_per_px": 0.023,
                    "lines_found": None,
                    "far_baseline_found": False,
                    "support": None,
                    "setup_score": 66.5,
                    "warnings": [],
                }
            },
            "retraining": {
                "recommended": True,
                "weak_tracking": True,
                "conditions": [],
                "note": "Ball tracking was weak on this match (a ball position in 45% of rally "
                "frames), although the lighting and court colour are within the range "
                "the ball detector was tuned on. This is informational: nothing is "
                "blocked, and every point is reviewed as usual.",
            },
        },
    )


def _export_record(
    seed: int, folder: Path, date: str = "2026-08-14", opponent: str = "Alex"
) -> MatchRecord:
    """A match imported from a SwingVision-shaped .xlsx with bounce columns.

    Args:
        seed: Seeds the synthetic shots.
        folder: Where the .xlsx is written.
        date: The match date.
        opponent: The opponent's name.

    Returns:
        The staged record, pointing at that export like a real import.
    """
    record = _tracked_record(date, opponent, flagged=False, seed=seed)
    path = folder / f"{date}_{opponent}_export.xlsx"
    _write_export(record, path)
    record.tracking = None
    for set_record in record.sets:
        for point in set_record.points:
            point.tracking = None
    record.source_file = str(path)
    record.import_notes = []
    return record


def _write_export(record: MatchRecord, path: Path) -> None:
    """Writes a tracked record's shots as a SwingVision-shaped .xlsx.

    Args:
        record: A record from _tracked_record (its tracking sidecar holds the shots).
        path: Where to save the workbook.
    """
    from openpyxl import Workbook

    shots = [RawShotRow(**row) for row in record.tracking["shots"]]
    workbook = Workbook()
    sets = workbook.active
    sets.title = "Sets"
    sets.append(["Set", "Host Score", "Guest Score", "Set Winner"])
    sets.append([1, 4, 2, "host"])
    workbook.create_sheet("Games").append(["Game", "Set", "Server", "Game Winner"])
    workbook.create_sheet("Points").append(
        ["Point", "Game", "Set", "Match Server", "Point Winner", "Detail"]
    )
    settings = workbook.create_sheet("Settings")
    settings.append(["Host Team", "Guest Team"])
    settings.append([HOST, GUEST])
    sheet = workbook.create_sheet("Shots")
    sheet.append(
        [
            "Point",
            "Shot",
            "Player",
            "Type",
            "Stroke",
            "Result",
            "Video Time",
            "Hit Side",
            "Bounce (x)",
            "Bounce (y)",
        ]
    )
    for shot in shots:
        stroke = "Forehand" if shot.stroke == "Unclear" else shot.stroke
        sheet.append(
            [
                shot.point_number,
                shot.shot_number,
                shot.player,
                shot.shot_type,
                stroke,
                shot.result,
                shot.video_time,
                shot.hit_side,
                shot.bounce_x,
                shot.bounce_y,
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def _phone_fixtures(folder: Path) -> None:
    """Files the phone-companion check uploads, as a phone would pick them.

    A valid export (so staging really runs), a few hundred KB of
    stand-in "video" - random bytes, never footage - big enough to need
    several chunks at the check's small chunk size, and junk.xlsx: the
    wrong file picked by mistake, which the laptop must refuse plainly.

    Args:
        folder: Where to write them (e2e/output/seed/phone/).
    """
    _write_export(_tracked_record("2026-09-12", "Riley", False, 21), folder / "match_export.xlsx")
    _write_export(_tracked_record("2026-09-14", "Casey", False, 23), folder / "slow_export.xlsx")
    (folder / "junk.xlsx").write_bytes(b"not a workbook")
    noise = random.Random(7)
    (folder / "match_clip.mp4").write_bytes(bytes(noise.getrandbits(8) for _ in range(400_000)))
    # Named as an iPhone camera roll names a long recording: upper-case .MOV,
    # a long stem. Drawn from its own generator, so match_clip.mp4 is unchanged.
    camera = random.Random(11)
    (folder / IPHONE_CLIP).write_bytes(bytes(camera.getrandbits(8) for _ in range(300_000)))
    # A practice video as first picked, and the same bytes under the name the
    # Photos picker may give it on a second pick after a reload.
    wall = random.Random(13)
    practice_bytes = bytes(wall.getrandbits(8) for _ in range(360_000))
    (folder / PRACTICE_CLIP).write_bytes(practice_bytes)
    (folder / PRACTICE_CLIP_REPICKED).write_bytes(practice_bytes)
    # A name with nothing ASCII in its stem: the phone must keep the extension.
    (folder / UNICODE_CLIP).write_bytes(practice_bytes[:200_000])
    # Same size as the practice clip, other bytes: a re-pick must not pass as it.
    (folder / PRACTICE_CLIP_IMPOSTOR).write_bytes(bytes(b ^ 0x5A for b in practice_bytes))


def _settle_games(record: MatchRecord) -> None:
    """Resolves an export record's Games & sets step, as a reviewer would.

    The finalized seed matches are past review: each open game is given to
    whoever won more of its points (the last one left unfinished), and each
    set kept as counted.
    """
    for _ in range(200):
        items = games_review.payload(record)["discrepancies"]
        if not items:
            return
        item = items[0]
        if item["kind"] in (games_review.SET_SCORE, games_review.EXTRA_GAMES):
            action = {"action": "accept_set", "set_number": item["set_number"], "use": "counted"}
        else:
            game = item["details"][0]
            won = sum(bool(p["point_won"]) for p in game["points"])
            winner = "host" if 2 * won >= len(game["points"]) else "guest"
            if game["last"] and item["kind"] == games_review.UNFINISHED_GAME:
                winner = "none"
            action = {"action": "game_won", "point": game["first"], "winner": winner}
        games_review.apply_action(record, action)


def _games_record(folder: Path) -> MatchRecord:
    """An export-shaped match whose points are all confirmed, with games to settle.

    Its set must add up to 4-2 (the Sets sheet); its first game's last
    point is turned around so that game no longer finishes, which is what
    the "Games & sets" step lists.
    """
    record = _export_record(7, folder, date="2026-09-07", opponent="Riley")
    record.pending_name = None
    record.games_review = games_review.new_block(games_review.build_target([(4, 2)]))
    games_review.rebuild(record)
    first_game = [p for p in record.sets[0].points if p.game_number == 1]
    last = first_game[-1]
    last.point_won = not last.point_won
    last.point_end_type = "winner" if last.point_won else "unforced_error"
    record.import_notes = games_review.summary_notes(record)
    return record


def _two_readings_record(folder: Path) -> MatchRecord:
    """An export-shaped match still flagged, whose first point was read twice.

    Its first flagged point carries a footage check with a second reading
    (stills alone) that disagrees with the first on the winner, so the
    review modal shows both readings side by side. Its media folder holds
    a stand-in video that `rallies_only_probe` says is far shorter than
    the sheet's times, so the footage panel offers the rallies-only path.

    Args:
        folder: Where the .xlsx is written.

    Returns:
        The staged record.
    """
    record = _export_record(13, folder, date="2026-09-09", opponent="Morgan")
    for set_record in record.sets:
        for point in set_record.points:
            point.needs_review = True
            point.confirmed_by = None
    first = record.sets[0].points[0]
    first.footage_check = {
        "verdict": "inconclusive",
        "point_end_type": first.point_end_type,
        "point_won": first.point_won,
        "winner": "tracked" if first.point_won else "opponent",
        "confidence": "medium",
        "reasoning": "The ball-path image shows the last ball landing inside the far baseline.",
        "at_net": "no",
        "server_seen": "tracked" if first.is_serving else "opponent",
        "evidence": "stills_and_ball_path",
        "second_reading": {
            "point_end_type": "unclear",
            "point_won": False,
            "winner": "unclear",
            "confidence": "medium",
            "reasoning": "From the stills alone the landing is hidden behind the net tape.",
            "evidence": "stills",
        },
    }
    return record


# The stand-in rallies-only video's name, and the length it is probed as:
# shorter than the sheet's latest shot (~726 s), as a rallies-only cut is.
RALLIES_ONLY_CLIP = "rallies_only.mp4"
RALLIES_ONLY_SECONDS = 120.0


def rallies_only_probe() -> None:
    """Makes the stand-in rallies-only video probe as a short recording.

    Its bytes are random (never footage), so the real ffmpeg cannot read a
    duration from it; every other file is probed as usual.
    """
    from swingvision_import import footage

    real = footage.probe_duration

    def probe(video, ffmpeg=None):
        if Path(video).name == RALLIES_ONLY_CLIP:
            return RALLIES_ONLY_SECONDS
        return real(video, ffmpeg)

    footage.probe_duration = probe


def slow_staging(opponent: str = SLOW_STAGING_OPPONENT, seconds: float = SLOW_STAGING_SECONDS):
    """Holds back staging of one opponent's phone submissions.

    Wraps the staging step's file hand-over (`webapp.api.assembled_uploads`)
    so a submission whose metadata names `opponent` waits `seconds` before
    staging starts. While it waits, a second /complete for it is refused as
    "already being staged" - the state the phone page must wait out. Every
    other submission stages at full speed.

    Args:
        opponent: The opponent name that slows staging.
        seconds: How long that staging is held back.
    """
    import webapp.api as api_module

    real = api_module.assembled_uploads

    @contextmanager
    def held_back(store, submission):
        if str(submission.metadata.get("opponent", "")) == opponent:
            time.sleep(seconds)
        with real(store, submission) as files:
            yield files

    api_module.assembled_uploads = held_back


def build(seed_dir: Path) -> tuple[ImportConfig, WebAppConfig]:
    """Writes the synthetic dataset afresh.

    Args:
        seed_dir: Where to write it; emptied first.

    Returns:
        The configs that point the app at it.
    """
    from ai.config import AICoachConfig  # after main() put the repo on sys.path

    shutil.rmtree(seed_dir, ignore_errors=True)
    imports = ImportConfig(pending_dir=seed_dir / "pending", db_path=seed_dir / "rallyai.db")
    web = WebAppConfig(
        uploads_dir=seed_dir / "uploads",
        media_dir=seed_dir / "media",
        submissions_dir=seed_dir / "submissions",
        coach=AICoachConfig(
            reports_dir=seed_dir / "ai_reports", journal_feedback_dir=seed_dir / "journal_feedback"
        ),
    )
    connection = get_connection(imports.db_path, imports.schema_path)
    try:
        finalized = (
            _export_record(3, web.uploads_dir),
            _tracked_record("2026-08-28", "Jordan", False, 5),
        )
        for record in finalized:
            _settle_games(record)
            save_pending(record, imports.pending_dir)
            match_id = finalize_and_load(connection, record)
        # What pipeline.finalize records on the staged file: the tracked
        # match knows which match row it became, so its tracking card can say
        # "Loaded, match #N".
        tracked = finalized[-1]
        tracked.loaded_match_id = match_id
        save_pending(tracked, imports.pending_dir)
    finally:
        connection.close()
    sam = _tracked_record("2026-09-02", "Sam", True, 11)
    save_pending(sam, imports.pending_dir)
    save_pending(_games_record(web.uploads_dir), imports.pending_dir)
    morgan = _two_readings_record(web.uploads_dir)
    save_pending(morgan, imports.pending_dir)
    from webapp.match_video import media_folder

    clip = web.media_dir / media_folder(morgan) / RALLIES_ONLY_CLIP
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(bytes(random.Random(13).getrandbits(8) for _ in range(4096)))
    # Labelling is already started for Sam, so the tool opens on its samples
    # in every viewport the checks run in.
    from tracking import benchmark

    labels = BENCHMARK
    view = benchmark.tracker_view(sam, read_checkpoints=False)
    split = benchmark.assign_split(labels, sam, "test")
    data = benchmark.new_label_file(
        sam, view, benchmark.sample_match(view, labels), split=split, config=labels
    )
    benchmark.save_labels(benchmark.label_path(labels, sam), data)
    _phone_fixtures(seed_dir / "phone")

    work = imports.pending_dir / "tracking_work"
    work.mkdir(parents=True, exist_ok=True)
    job = {
        "json_filename": "2026-09-05_Casey.json",
        "argv": ["match.mp4"],
        "date": "2026-09-05",
        "opponent": "Casey",
        "video": "casey_match.mp4",
        "launches": 1,
        "pid": 0,
        "started_at": 1_790_000_000,
    }
    (work / "2026-09-05_Casey.job.json").write_text(json.dumps(job), "utf-8")
    progress = {
        "stage": "tracking",
        "chunks_total": 20,
        "chunks_done": 7,
        "chunks_resumed": 2,
        "video_seconds": 5400.0,
        "video_seconds_done": 1890.0,
        "elapsed_seconds": 9000.0,
        "eta_seconds": 16740.0,
        "seconds_per_video_minute": 318.0,
        "message": "Chunk 7/20 tracked.",
    }
    (work / "2026-09-05_Casey.progress.json").write_text(json.dumps(progress), "utf-8")
    # The finalized tracked match's own job: staged (its file is there, its
    # process long gone) and loaded. Started before Casey's, so listed after.
    loaded_job = {
        "json_filename": tracked.pending_name,
        "argv": ["jordan_match.mp4"],
        "date": tracked.date,
        "opponent": tracked.opponent,
        "video": "jordan_match.mp4",
        "launches": 1,
        "pid": 0,
        "started_at": 1_789_000_000,
    }
    (work / f"{Path(tracked.pending_name).stem}.job.json").write_text(
        json.dumps(loaded_job), "utf-8"
    )

    import cv2

    from tests.tracking.conftest import make_camera, render_court

    court = render_court(make_camera(height=2.47, back=5.0, aim_y=6.0))
    cv2.imwrite(str(seed_dir / "setup_court.png"), court[:, :, ::-1])
    # A tracked wall-practice session with a skeleton, for footage review.
    from e2e.practice_review_seed import seed as seed_practice_review

    seed_practice_review(web.media_dir)
    # A staged tracked match with its recording, for match footage review.
    from e2e.match_review_seed import seed as seed_match_review

    seed_match_review(imports.pending_dir, web.media_dir)
    return imports, web


class _Frame:
    """A decoded frame: a timestamp and RGB pixels."""

    def __init__(self, pts: float, image) -> None:
        self.pts = pts
        self.image = image


def synthetic_frames(video, start: float, end: float, width):
    """Frames for the labelling tool and the correction UI, drawn, never decoded.

    A green court with white lines and a yellow ball moving across it, at
    50 fps - enough for every frame-stepping control to be exercised with no
    video on disk.
    """
    import numpy as np

    width = int(width or 1280)
    height = width * 9 // 16
    k = int(np.ceil(max(0.0, start) * 50 - 1e-9))
    while k / 50 <= end:
        t = k / 50
        image = np.empty((height, width, 3), dtype=np.uint8)
        image[:] = (54, 110, 84)
        for row in (height // 5, height // 2, height * 9 // 10):
            image[row : row + 2, width // 8 : width * 7 // 8] = 235
        x = int((0.2 + 0.6 * ((t * 0.37) % 1.0)) * width)
        y = int((0.3 + 0.4 * ((t * 0.21) % 1.0)) * height)
        image[max(0, y - 4) : y + 4, max(0, x - 4) : x + 4] = (230, 230, 40)
        yield _Frame(t, image)
        k += 1


def main(argv: list[str] | None = None) -> int:
    """Builds the dataset and serves it until stopped.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=SEED_DIR,
        help="where the dataset is written (a second server on another port needs its own)",
    )
    args = parser.parse_args(argv)
    global BENCHMARK
    if args.seed_dir != SEED_DIR:
        BENCHMARK = BenchmarkConfig(labels_dir=args.seed_dir / "labels", ball_frames=24)
    imports, web = build(args.seed_dir)
    slow_staging()
    rallies_only_probe()
    create_app(
        imports,
        web,
        tracking_launcher=NoLaunch(),
        practice_launcher=NoLaunch(),
        benchmark_config=BENCHMARK,
        frame_reader=synthetic_frames,
    ).run(host="127.0.0.1", port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
