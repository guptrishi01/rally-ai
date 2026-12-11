"""CLI: check the camera setup from a photo or a short clip, before recording a match.

Point the phone the way it will record, take a photo or about five seconds of
video, and run this on it. It finds the court with the tracker's own code,
recovers where the camera is, and says what to change - before a 95-minute
match, not after. See `tracking.setup_check` for what is measured and what is
only predicted.

Usage:
    python scripts/check_setup.py setup.jpg [--record 1080p60] [--preview out.jpg]
    python scripts/check_setup.py setup.mp4 [--at 0] [--json]

`--record` matters for a photo only (a photo cannot say how the video will be
recorded); a clip's own resolution and frame rate are used. Exit status: 0
when the setup needs no fix, 1 when something should be fixed first (including
a photo whose court only one reading found), 2 when the court could not be
measured or its readings could not be confirmed, 3 when the file could not be
read.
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
from tracking import setup_check  # noqa: E402

_MARK = {setup_check.FIX: "FIX", setup_check.IMPROVE: "TRY", setup_check.OK: "ok "}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: Arguments; the real command line when None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Check the camera setup before recording.")
    parser.add_argument("path", type=Path, help="A photo, or a short video clip.")
    parser.add_argument(
        "--record",
        choices=sorted(setup_check.RECORD_MODES),
        default=None,
        help="For a photo: the mode the match will be recorded in (default: 1080p, fps unknown).",
    )
    parser.add_argument(
        "--at", type=float, default=0.0, help="For a video: where sampling starts, seconds."
    )
    parser.add_argument("--preview", type=Path, help="Write the annotated preview (JPEG) here.")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    return parser.parse_args(argv)


def render(result: setup_check.SetupCheck) -> str:
    """Formats a result for the terminal.

    Args:
        result: The check.

    Returns:
        Plain text, one fact per line.
    """
    lines = []
    if not result.ok:
        found = result.confirmation is not None and bool(result.confirmation.agreeing)
        # A court found but not confirmed was measured - in more than one place,
        # or by too few readings - so "could not measure" would be false.
        heading = "Could not confirm the court." if found else "Could not measure the setup."
        lines.append(f"{heading} {result.reason}")
        lines.extend(f"  - {hint}" for hint in result.hints)
        return "\n".join(lines)
    pose, view, source = result.pose, result.far_baseline, result.source
    lines.append(result.headline)
    parts = result.score_parts
    lines.append(
        f"Score {result.score:.1f}/100 ({result.rating}) - far-end resolution "
        f"{parts['far']:.2f}, fit {parts['fit']:.2f}, lines found {parts['lines']:.2f}; "
        f"far m/px {result.quality['far_depth_m_per_px']:.3f}."
    )
    lines.append(
        f"Camera: {pose.height_m:.2f} m high, {pose.setback_m:.2f} m behind the baseline, "
        f"{pose.lateral_m:+.2f} m sideways, tilted {pose.tilt_down_deg:.1f} deg down, "
        f"yaw {pose.yaw_deg:+.1f}, roll {pose.roll_deg:+.1f}, HFOV {pose.hfov_deg:.0f} deg."
    )
    lines.append(
        f"Far baseline: {'found' if view.found else 'NOT found'}; "
        f"{view.clearance_px:+.1f} px / {view.clearance_cm:+.1f} cm against the tape's top; "
        f"clears at {view.height_needed_m:.2f} m "
        f"(h = (0.914 + {view.margin_m:.3f}) x (23.77 + {pose.setback_m:.2f}) / 11.885)."
    )
    lines.append("")
    lines.append("Advice:")
    lines.extend(f"  {_MARK[item.severity]} {item.text}" for item in result.advice)
    lines.append("")
    lines.append("Predicted (geometry, not measured):")
    for item in result.predictions:
        width, height = item.record_size
        lines.append(
            f"  {item.label} [{width}x{height}]: score {item.setup_score:.1f}, far m/px "
            f"{item.far_depth_m_per_px:.3f}, far baseline "
            f"{'visible' if item.far_visible else 'hidden'}, tilt {item.tilt_down_deg:.0f} deg"
        )
    for note in source.notes:
        lines.append(f"Note: {note}")
    lines.append("")
    lines.extend(f"Limit: {limit}" for limit in result.limits)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Runs the check.

    Args:
        argv: Arguments; the real command line when None.

    Returns:
        The exit status (see the module docstring).
    """
    configure_logging()
    args = parse_args(argv)
    config = setup_check.with_record_mode(setup_check.SetupCheckConfig(), args.record)
    try:
        result = setup_check.check_setup(args.path, config, at=args.at)
    except setup_check.SetupCheckError as error:
        print(error, file=sys.stderr)
        return 3
    if args.preview is not None and result.preview is not None:
        args.preview.write_bytes(result.preview_jpeg())
    print(json.dumps(result.to_dict(), indent=2) if args.json else render(result))
    if not result.ok:
        return 2
    return 0 if result.ready else 1


if __name__ == "__main__":
    sys.exit(main())
