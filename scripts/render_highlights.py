"""CLI: render overlay clips and highlight reels from a tracked match.

Usage:
    # One stretch with the overlay (ball path, bounces, labels, mini-court, score):
    python scripts/render_highlights.py clip MATCH.json --video REC.mp4 \\
        --start 1213 --end 1250 --out OUT/clip.mp4

    # One point with the overlay:
    python scripts/render_highlights.py clip MATCH.json --video REC.mp4 --point s1g5p2 \\
        --out OUT/point.mp4

    # A reel: the 5 longest rallies, stream-copied (only title cards encoded):
    python scripts/render_highlights.py reel MATCH.json --video REC.mp4 --select longest \\
        --count 5 --out OUT/longest.mp4

    # A reel of picked points with the overlay drawn on each:
    python scripts/render_highlights.py reel MATCH.json --video REC.mp4 --select picked \\
        --points s1g1p4,s1g5p2 --overlay --out OUT/picked.mp4

MATCH.json is a staged match tracked by Rally AI's own tracker; --video
defaults to the recording it was tracked from. Overlays are drawn only from
that tracking, never from a SwingVision export. Each video gets a manifest
(<name>.json) with its resolution, duration, codec and how each segment was
made. Write outside the repository: this is personal footage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from outputs import highlights, match_view  # noqa: E402
from outputs.config import HighlightConfig  # noqa: E402
from outputs.render import RenderProgress  # noqa: E402
from swingvision_import.review import load_pending  # noqa: E402


def _print_progress(progress: RenderProgress) -> None:
    """Prints a render's progress on one updating line."""
    if progress.frames_total:
        share = progress.frames_done / progress.frames_total
        line = f"[{progress.stage}] {progress.message} ({share:.0%})"
    else:
        line = f"[{progress.stage}] {progress.message}"
    end = "\n" if progress.stage in ("done", "joining", "title", "copying") else "\r"
    print(line.ljust(90), end=end, flush=True)


def _video(record, given: Path | None) -> Path:
    """The recording to cut: the one given, else the one tracked."""
    if given is not None:
        return given
    tracked = ((record.tracking or {}).get("video") or {}).get("path")
    if not tracked:
        raise SystemExit("This match records no video path; pass --video.")
    return Path(tracked)


def main(argv: list[str] | None = None) -> int:
    """Parses arguments and renders a clip or a reel.

    Args:
        argv: Arguments (sys.argv when None).

    Returns:
        0 on success, 1 when the output did not decode cleanly, 2 when the
        request could not be rendered.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("clip", "reel"):
        command = sub.add_parser(name)
        command.add_argument("match", type=Path, help="The staged match's JSON.")
        command.add_argument("--video", type=Path, help="The original recording.")
        command.add_argument("--out", type=Path, required=True, help="The MP4 to write.")
        command.add_argument("--width", type=int, help="Output width (overlay only).")
        command.add_argument("--work-folder", type=Path, help="The tracker's work folder.")
    clip = sub.choices["clip"]
    clip.add_argument("--start", type=float, help="First moment, video PTS seconds.")
    clip.add_argument("--end", type=float, help="End, video PTS seconds.")
    clip.add_argument("--point", help="A point id, e.g. s1g5p2.")
    reel = sub.choices["reel"]
    reel.add_argument("--select", choices=highlights.SELECTIONS, default="longest")
    reel.add_argument("--count", type=int, default=HighlightConfig.longest_count)
    reel.add_argument("--points", default="", help="Comma-separated point ids for picked.")
    reel.add_argument("--overlay", action="store_true", help="Draw the overlay on each point.")
    reel.add_argument("--no-titles", action="store_true", help="Leave out title cards.")
    args = parser.parse_args(argv)
    configure_logging()
    record = load_pending(args.match)
    video = _video(record, args.video)
    try:
        if args.command == "clip":
            manifest = highlights.render_clip(
                record,
                video,
                args.out,
                start=args.start,
                end=args.end,
                point=args.point,
                width=args.width,
                work_folder=args.work_folder,
                progress=_print_progress,
            )
        else:
            config = HighlightConfig(title_seconds=0.0) if args.no_titles else HighlightConfig()
            chosen, notes = highlights.select_points(
                match_view.build_views(record),
                args.select,
                args.count,
                [p for p in args.points.split(",") if p.strip()],
            )
            manifest = highlights.render_reel(
                record,
                video,
                args.out,
                chosen,
                overlay=args.overlay,
                width=args.width,
                work_folder=args.work_folder,
                config=config,
                progress=_print_progress,
                notes=notes,
            )
    except highlights.HighlightError as error:
        print(f"Cannot render: {error}")
        return 2
    print(
        f"{manifest.output}: {manifest.resolution}, {manifest.duration_seconds:.2f} s, "
        f"{manifest.video_codec}, {manifest.size_bytes / 1e6:.1f} MB, "
        f"rendered in {manifest.render_seconds:.0f} s"
    )
    for segment in manifest.segments:
        print(f"  {segment['kind']:5} {segment.get('point_id') or '':8} {segment['method']}")
    for note in manifest.notes:
        print(f"note: {note}")
    if manifest.decode_errors:
        print(f"DECODE ERRORS: {manifest.decode_errors[:5]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
