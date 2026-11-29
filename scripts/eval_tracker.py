"""CLI: score a tracked match against a SwingVision export and the reviewer's confirmations.

Usage:
    python scripts/eval_tracker.py <pending.json> --reference export.xlsx \\
        [--clock-offset 1.99] [--start 355 --end 600] [--tolerance 0.15] \\
        [--json results.json]

    # No export? Score against the points a person has confirmed in review:
    python scripts/eval_tracker.py <pending.json>

`<pending.json>` is a match staged by `scripts/track_match.py` - a whole
match, or a `--start/--end` stretch of one. The export is a *weak*
reference: SwingVision's own tracking has errors and gaps, so its numbers
are reported as agreement, never as accuracy. Confirmed points (the review
modal's "confirm") are human judgements and are always scored when there
are any.

Against the export the output has two parts: shots (recall and precision by
end, who served, who won) and **points** - which reference points the
tracker found one-to-one, missed, split, merged or added, with host-won and
server-identity agreement on the one-to-one ones and both set scores. The
full point-alignment table goes into `--json`.

`--footage-labels` is the scorer that matters most: a small JSON file of
points and changes of ends that somebody checked **against the video
itself** (see `tracking.evaluate.compare_footage` for its shape; times are
on the video's own clock). The footage is the truth; the export is only a
convenient index of where to look.

`--benchmark labels.json` scores against a benchmark label file made in the
labelling tool (`tracking.benchmark`): ball localisation (median / P90
pixels, by image half and tracker state), hit / bounce / net F1 at
`--event-tolerance` seconds in complete windows, hitter / stroke / result
accuracy with abstain rates, and point boundaries and winners - every
number with its denominator. Review corrections in the file are scored
apart (they are biased towards shots that were wrong).

`--clock-offset` is added to the export's `Video Time` to put it on the
video's clock (1.99s on the 2026-08-21 recording, measured from its audio).
Without it the offset is estimated by pairing shots, and the output says
so.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.parse import SwingVisionParser  # noqa: E402
from swingvision_import.raw import RawShotRow  # noqa: E402
from swingvision_import.review import load_pending  # noqa: E402
from tracking import benchmark, benchmark_eval, evaluate  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pending", type=Path, help="a match staged by the tracker")
    parser.add_argument("--reference", type=Path, help="a SwingVision .xlsx of the same match")
    parser.add_argument("--clock-offset", type=float, help="added to the export's times")
    parser.add_argument("--start", type=float, help="score from here (video clock, seconds)")
    parser.add_argument("--end", type=float, help="score up to here")
    parser.add_argument("--tolerance", type=float, default=0.15, help="shot pairing, seconds")
    parser.add_argument("--serve-tolerance", type=float, default=0.3, help="serve pairing")
    parser.add_argument(
        "--footage-labels", type=Path, help="JSON labels checked against the video itself"
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        help="a benchmark label file made in the labelling tool (tracking.benchmark)",
    )
    parser.add_argument(
        "--event-tolerance",
        type=float,
        default=0.15,
        help="benchmark event matching tolerance, seconds (frames = round(t x fps))",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="score the benchmark without reading the run's checkpoints (no ball/bounces)",
    )
    parser.add_argument("--json", type=Path, help="also write the results here as JSON")
    return parser


def evaluate_staged(args: argparse.Namespace) -> dict:
    """Runs every comparison the inputs allow and prints them.

    Args:
        args: Parsed arguments.

    Returns:
        The results, JSON-ready: "reference" (or None), "points" and
        "footage" when asked for, and "confirmed".

    Raises:
        ValueError: If the staged match was not made by the tracker.
    """
    record = load_pending(args.pending)
    if not record.tracking or record.tracking.get("shots") is None:
        raise ValueError(f"{args.pending.name} was not staged by the tracker: nothing to score.")
    tracking = record.tracking
    rows = [RawShotRow(**row) for row in tracking["shots"]]
    host = (tracking.get("settings") or {}).get("host_name", "")
    results: dict = {"pending": str(args.pending), "reference": None}
    # Who won is scored in three rows - called, suggested, no winner -
    # for a match staged with calls; None for one staged before them.
    calls = evaluate.winner_calls(record) or None
    if args.reference is not None:
        export = SwingVisionParser(ImportConfig()).parse(args.reference)
        tracked_range = tracking.get("range")
        window = None
        if args.start is not None or args.end is not None or tracked_range:
            low = args.start if args.start is not None else (tracked_range or [None, None])[0]
            high = args.end if args.end is not None else (tracked_range or [None, None])[1]
            window = (float(low), float(high))
        comparison = evaluate.compare_shots(
            export.shots,
            rows,
            reference_host=export.settings.host_name,
            tracker_host=host,
            clock_offset=args.clock_offset,
            tolerance=args.tolerance,
            serve_tolerance=args.serve_tolerance,
            window=window,
            confidence=evaluate.tracker_confidence(tracking),
            calls=calls,
        )
        print("\n".join(comparison.lines()))
        results["reference"] = {"file": args.reference.name, **comparison.to_dict()}
        points = evaluate.compare_points(
            export.shots,
            rows,
            reference_host=export.settings.host_name,
            tracker_host=host,
            clock_offset=comparison.clock_offset,
            window=window,
            calls=calls,
            staged_sets=[(one.games_won, one.games_lost) for one in record.sets],
            staged_sources=[
                str(one.get("source", ""))
                for one in (tracking.get("score") or {}).get("sets") or []
            ],
        )
        print("\n".join(points.lines()))
        results["points"] = points.to_dict()
    if args.footage_labels is not None:
        labels = json.loads(args.footage_labels.read_text(encoding="utf-8"))
        swaps = [swap["pts"] for swap in (tracking.get("ends") or {}).get("swaps") or []]
        covered = tracking.get("range")
        footage = evaluate.compare_footage(
            labels, rows, host, swaps, window=tuple(covered) if covered else None, calls=calls
        )
        print("\n".join(footage.lines()))
        results["footage"] = {"file": args.footage_labels.name, **footage.to_dict()}
    if args.benchmark is not None:
        labels = benchmark.load_labels(args.benchmark)
        if labels["match"].get("key") != benchmark.match_key(record):
            print(
                f"Note: {args.benchmark.name} labels {labels['match'].get('key')}, scored "
                f"against {benchmark.match_key(record)}."
            )
        view = benchmark.tracker_view(record, read_checkpoints=not args.no_checkpoints)
        report = benchmark_eval.score(labels, view, tolerance_s=args.event_tolerance)
        print("\n".join(report.lines()))
        results["benchmark"] = {"file": args.benchmark.name, **report.to_dict()}
    confirmed = evaluate.compare_confirmed(record)
    print("\n".join(confirmed.lines()))
    results["confirmed"] = confirmed.to_dict()
    return results


def main(argv: list[str] | None = None) -> int:
    """Scores the staged match and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 when scored, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        results = evaluate_staged(args)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
