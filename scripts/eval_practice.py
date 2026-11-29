"""CLI: score a staged practice session against your own notes of it.

Usage:
    python scripts/eval_practice.py <session.practice.json> truth.json \\
        [--out report.json] [--tolerance 0.25] [--measured-only]

The truth file is what you wrote down during a scripted wall session -
each block's start time, its stroke, how many hits and misses (see
docs/practice-sessions.md for the template). Per block it reports hit
recall and precision (count bounds, or exact when you marked hit_times),
stroke accuracy (every hit in a "forehands" block is a forehand), how often
the tracker abstained, and how steady the timing between hits was.

Nothing is inferred into the truth: a block with no count gets no hit
score, a "mixed" block no stroke score, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from tracking.practice import truth as truth_stage  # noqa: E402
from tracking.practice.session import load_session  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Defines the command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("session", type=Path, help="The staged .practice.json file.")
    parser.add_argument("truth", type=Path, help="Your truth file (JSON).")
    parser.add_argument("--out", type=Path, help="Where to write the report as JSON.")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=truth_stage.EvaluationConfig.match_tolerance,
        help="Seconds a detected hit may be from a marked hit_time and still match.",
    )
    parser.add_argument(
        "--measured-only",
        action="store_true",
        help="Score only hits seen in the picture, leaving out inferred ones.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Scores the session and prints the report.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        0 on success, 2 when a file cannot be read.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        session = load_session(args.session)
        truth = truth_stage.load_truth(args.truth)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    config = truth_stage.EvaluationConfig(
        match_tolerance=args.tolerance, measured_only=args.measured_only
    )
    report = truth_stage.evaluate(session, truth, config)
    print(truth_stage.format_report(report))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
