"""CLI: a wall-practice video -> a staged practice session (JSON), and optionally its score.

Usage:
    python scripts/track_practice.py wall.mp4

    # Part of the recording, left-handed, with floor marks, then score it:
    python scripts/track_practice.py wall.mp4 --start 30 --end 720 --hand left \\
        --floor-marks marks.json --truth truth.json

    # Faster, strokes from the ball alone, into a folder of your choice:
    python scripts/track_practice.py wall.mp4 --no-pose --out-dir C:/scratch/practice

A practice session is one player hitting against a wall: hits, rallies,
strokes and timing, with no serves, points or score. The session is staged
as JSON in a per-user folder outside the repository (printed at the end),
never written to the database, and needs no review - nothing in it is
scored. Every hit still says how it was found (measured, interpolated,
inferred) and an unknown stroke stays unknown.

Calibration is optional. Without it the session is read in image space and
the file says what that costs (no positions in metres, no speeds). With
--floor-marks (four or more measured floor points, see
docs/practice-sessions.md) or --keypoints (court keypoints, as for
track_match.py) the player's position is placed in metres.

--truth scores the session against your own notes of a scripted session
(the same as running scripts/eval_practice.py afterwards). Spoken block
cues are not detected from the audio: write each block's start time.

A session already staged for this video and range is not tracked again
unless --force.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.awake import awake_while  # noqa: E402
from tracking.pipeline import ManualKeypoints  # noqa: E402
from tracking.practice import truth as truth_stage  # noqa: E402
from tracking.practice.config import PracticeConfig  # noqa: E402
from tracking.practice.ground import load_floor_marks  # noqa: E402
from tracking.practice.pipeline import (  # noqa: E402
    PracticeError,
    PracticePipeline,
    PracticeProgress,
    PracticeStages,
)
from tracking.practice.positions import positions_statement  # noqa: E402
from tracking.practice.session import load_session  # noqa: E402


def _seconds(value: str) -> float:
    """argparse type for a time: seconds or m:ss / h:mm:ss.

    Args:
        value: The raw argument.

    Returns:
        Seconds.

    Raises:
        argparse.ArgumentTypeError: If it is not a time.
    """
    try:
        return truth_stage.parse_time(value, "time")
    except truth_stage.TruthError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    """Defines the command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, help="The wall-practice recording.")
    parser.add_argument("--start", type=_seconds, help="First moment to track (s or m:ss).")
    parser.add_argument("--end", type=_seconds, help="Last moment to track (s or m:ss).")
    parser.add_argument("--hand", choices=["right", "left"], default="right",
                        help="The hand you hold the racket in (default right).")
    parser.add_argument("--floor-marks", type=Path,
                        help="JSON of measured floor points clicked on a full-size frame.")
    parser.add_argument("--keypoints", type=Path,
                        help="JSON of court keypoints clicked on a full-size frame.")
    parser.add_argument("--no-auto-calibration", action="store_true",
                        help="Do not try automatic court calibration (it rarely works at a wall).")
    parser.add_argument("--no-pose", action="store_true",
                        help="Name strokes from the ball alone (faster, more unknowns).")
    parser.add_argument("--process-width", type=int, default=PracticeConfig.process_width,
                        help="Width frames are scaled to before tracking (default 1280).")
    parser.add_argument("--out-dir", type=Path,
                        help="Where to stage the session (default: a per-user folder outside "
                        "the repository).")
    parser.add_argument("--force", action="store_true",
                        help="Track again even if this session is already staged.")
    parser.add_argument("--truth", type=Path,
                        help="Your notes of a scripted session; scores the session against them.")
    return parser


def summary_lines(session: dict) -> list[str]:
    """What a person reads after a run.

    Args:
        session: The staged session.

    Returns:
        Lines: the counts, rallies, strokes, timing, and what was not measured.
    """
    stats = session["stats"]
    per = stats["hits_per_rally"]
    lines = [
        f"Hits: {stats['hits']} ({stats['hits_by_provenance']['measured']} seen, "
        f"{stats['hits_by_provenance']['interpolated']} bridged, "
        f"{stats['hits_by_provenance']['inferred']} inferred; "
        f"{stats['hits_confirmed_by_sound']} confirmed by sound)",
        f"Rallies: {stats['rallies']} - longest {per['longest']} hits, mean {per['mean']}",
        f"Strokes: {stats['strokes']}",
        f"Sides: {stats['sides']}",
    ]
    tempo = stats.get("tempo_seconds")
    if tempo:
        lines.append(
            f"Tempo: median {tempo['median']:.2f}s between hits (IQR {tempo['iqr']:.2f}s, "
            f"n={tempo['n']})"
        )
    lines.append(f"Positions: {positions_statement(session)}")
    if "position_m" in stats:
        position = stats["position_m"]
        lines.append(
            f"Where you stood: median {position['median']} m, spread (std) {position['std']} m"
        )
    ball = session["ball"]
    lines.append(
        f"Ball seen in {ball.get('rally_coverage') or 0:.0%} of rally frames; player found in "
        f"{session['player']['found']:.0%} of frames looked at."
    )
    lines += [f"NOT MEASURED: {line}" for line in session["not_measured"]]
    lines += [f"NOTE: {line}" for line in session["notes"]]
    return lines


@awake_while
def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, tracks and stages the session, and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        0 when staged (or already staged), 2 on a problem the user can fix.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    if not args.video.is_file():
        parser.exit(2, f"error: no such video: {args.video}\n")
    try:
        config = PracticeConfig(
            handedness=args.hand, process_width=args.process_width, output_dir=args.out_dir
        )
        truth = truth_stage.load_truth(args.truth) if args.truth else None
        marks = load_floor_marks(args.floor_marks) if args.floor_marks else None
        keypoints = ManualKeypoints.from_file(args.keypoints) if args.keypoints else None
        stages = PracticeStages(
            use_pose=not args.no_pose, try_automatic_calibration=not args.no_auto_calibration
        )
        path = PracticePipeline(config, stages).run(
            args.video,
            start=args.start,
            end=args.end,
            floor_marks=marks,
            keypoints=keypoints,
            force=args.force,
            progress=lambda p: print(format_progress(p), flush=True),
        )
    except (PracticeError, ValueError, OSError, video_stage.VideoError) as error:
        parser.exit(2, f"error: {error}\n")
    session = load_session(path)
    print(f"Staged: {path}")
    for line in summary_lines(session):
        print(line)
    if truth is not None:
        report = truth_stage.evaluate(session, truth)
        out = path.with_name(path.name.replace(".practice.json", ".validation.json"))
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print()
        print(truth_stage.format_report(report))
        print(f"\nValidation report: {out}")
    return 0


def format_progress(progress: PracticeProgress) -> str:
    """One line describing a progress report.

    Args:
        progress: The report.

    Returns:
        The line.
    """
    return f"[{progress.stage} {progress.fraction:.0%}] {progress.message}".rstrip()


if __name__ == "__main__":
    sys.exit(main())
