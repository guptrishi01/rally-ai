"""CLI: a tracked wall-practice session -> an MP4 with the player's skeleton drawn on.

Usage:
    # Every rally (plus a short pad), a title card between them:
    python scripts/render_practice.py SESSION.practice.json wall.mp4 --out C:/clips/wall.mp4

    # One stretch, rendered continuously:
    python scripts/render_practice.py SESSION.practice.json wall.mp4 --start 1:30 --end 2:10 \\
        --all --out C:/clips/stretch.mp4

    # The 3 longest rallies, pose on every 3rd frame, 540 rows:
    python scripts/render_practice.py SESSION.practice.json wall.mp4 --longest-rallies 3 \\
        --pose-stride 3 --height 540 --out C:/clips/best.mp4

SESSION.practice.json is what scripts/track_practice.py staged. The overlay
shows the body as joints and limbs (solid where the pose model found them
in that frame, dashed between pose frames, nothing where it found nobody),
the ball, each hit with the stroke the session recorded, and a running
count of hits, forehands, backhands and the current rally's length. No ball
speed is shown: practice mode does not measure one.

Progress lines read "[stage NN%] message". The MP4's manifest is written
beside it with a .json suffix (wall.mp4 -> wall.json); its path is printed
last as "Manifest: <path>".

The output must be outside the repository, or under its git-ignored
data/media/ folder (the default, data/media/practice/). This is personal
footage.

Exit status: 0 done; 1 rendered but the output did not decode cleanly;
2 could not render (no such file, unreadable video, a session with no hits
or no tracks, a missing or mismatched pose model, a bad range or output).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from outputs import media  # noqa: E402
from outputs.practice_overlay import (  # noqa: E402
    PracticeOverlayConfig,
    PracticeOverlayError,
    format_progress,
    render_practice_overlay,
)
from tracking import models  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.awake import awake_while  # noqa: E402
from tracking.practice import truth as truth_stage  # noqa: E402
from tracking.practice.session import load_session  # noqa: E402

MEDIA_ROOT = _REPO_ROOT / "data" / "media"
DEFAULT_FOLDER = MEDIA_ROOT / "practice"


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
    parser.add_argument("session", type=Path, help="The staged .practice.json.")
    parser.add_argument("video", type=Path, help="The recording the session was tracked from.")
    parser.add_argument("--out", type=Path,
                        help="The MP4 to write (default: data/media/practice/<session>.mp4).")
    parser.add_argument("--start", type=_seconds, help="First moment (s or m:ss).")
    parser.add_argument("--end", type=_seconds, help="Last moment (s or m:ss).")
    parser.add_argument("--longest-rallies", type=int, metavar="N",
                        help="Render only the N longest rallies (not with --start/--end).")
    parser.add_argument("--pose-stride", type=int, default=PracticeOverlayConfig.pose_stride,
                        help="Run pose on every N-th rendered frame (default 2).")
    parser.add_argument("--height", type=int, default=PracticeOverlayConfig.output_height,
                        help="Output height in pixels, never upscaled (default 720).")
    parser.add_argument("--all", action="store_true",
                        help="Render the whole range continuously, not only the rallies.")
    return parser


def output_allowed(out: Path, repo_root: Path = _REPO_ROOT) -> bool:
    """Whether footage may be written here: outside the repo, or under data/media/.

    Args:
        out: The output file.
        repo_root: The repository's root.

    Returns:
        True when allowed.
    """
    resolved = out.resolve()
    root = repo_root.resolve()
    if resolved != root and root not in resolved.parents:
        return True
    return (root / "data" / "media") in resolved.parents


def default_out(session: Path) -> Path:
    """Where the overlay goes when --out is not given.

    Args:
        session: The session file.

    Returns:
        `data/media/practice/<session name without .practice.json>.mp4`.
    """
    stem = session.name.removesuffix(".practice.json").removesuffix(".json")
    return DEFAULT_FOLDER / f"{stem}.mp4"


@awake_while
def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, renders the overlay and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status (see the module docstring).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    out = args.out or default_out(args.session)
    if not output_allowed(out):
        print("error: write the overlay outside the repository, or under data/media/ "
              "(this is personal footage).", file=sys.stderr)
        return 2
    if not args.video.is_file():
        print(f"error: no such video: {args.video}", file=sys.stderr)
        return 2
    try:
        config = PracticeOverlayConfig(
            start=args.start,
            end=args.end,
            longest_rallies=args.longest_rallies,
            rallies_only=not args.all,
            pose_stride=args.pose_stride,
            output_height=args.height,
        )
        session = load_session(args.session)
        manifest = render_practice_overlay(
            session,
            args.video,
            out,
            config,
            progress=lambda p: print(format_progress(p), flush=True),
            session_name=args.session.name,
        )
    except models.ModelError as error:
        print(f"error: the pose model could not be loaded: {error}", file=sys.stderr)
        return 2
    except (media.MediaError, video_stage.VideoError) as error:
        print(f"error: the video could not be read: {error}", file=sys.stderr)
        return 2
    except (PracticeOverlayError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    pose = manifest["pose"]
    print(
        f"{out}: {manifest['resolution']}, {manifest['duration_seconds']} s, "
        f"{manifest['frames_written']} frames, {manifest['seconds_per_frame']} s per frame; "
        f"pose found in {pose['found']} of {pose['runs']} runs"
    )
    for note in manifest["notes"]:
        print(f"note: {note}")
    print(f"Manifest: {out.with_suffix('.json')}")
    if manifest["decode_errors"]:
        print(f"DECODE ERRORS: {manifest['decode_errors'][:5]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
