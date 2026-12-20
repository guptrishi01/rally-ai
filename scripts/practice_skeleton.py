"""Computes a practice session's skeleton for footage review (experimental).

    python scripts/practice_skeleton.py <session>.practice.json wall.mp4
    python scripts/practice_skeleton.py <session>.practice.json wall.mp4 --scope all --pose-hz 15

Runs the pinned pose model on the player's crop (the box the session
tracked), about `--pose-hz` times a second, over the padded rallies
(`--scope rallies`, the default) or the whole tracked range (`--scope
all`), and writes the keypoints as a small compressed archive
(`outputs.practice_review.save_pose_track`). The footage-review view draws
them over the original recording in the browser - nothing is re-encoded.

This is the one heavy step of footage review: pose costs tens of
milliseconds a frame on a laptop CPU, plus decoding the stretches posed.

Output: beside the session as `<session>.skeleton.npz` unless `--out`,
which must be outside the repository or under the git-ignored
`data/media/` (it is derived from personal footage).

Exit status: 0 done; 2 could not run (no such file, not a session, a
session without per-frame tracks, the wrong video, an unreadable video, a
missing or mismatched pose model, a bad option or output).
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
from outputs import practice_review as review  # noqa: E402
from outputs.practice_overlay import check_video  # noqa: E402
from tracking import models  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.practice.session import load_session  # noqa: E402


def load_pose_estimator():
    """The pinned pose model (`practice_overlay.load_pose_estimator`)."""
    from outputs.practice_overlay import load_pose_estimator as load

    return load()


def default_frames(video, start: float, end: float, width: int, every: int):
    """Decodes every `every`-th frame of a stretch at the processed width.

    Args:
        video: The recording.
        start: First moment, PTS seconds.
        end: Last moment.
        width: The session's processed width (keypoints share its pixels).
        every: Decoder stride.

    Returns:
        The frames, each with `.pts` and `.image`.
    """
    return video_stage.iter_frames(video, start=start, end=end, stride=every, width=width)


def output_allowed(out: Path, repo_root: Path = _REPO_ROOT) -> bool:
    """Whether the skeleton may be written here: outside the repo, or under data/media/.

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
    """`<session without .practice.json>.skeleton.npz`, beside the session."""
    stem = session.name.removesuffix(".practice.json").removesuffix(".json")
    return session.with_name(f"{stem}.skeleton.npz")


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("session", type=Path, help="The staged .practice.json.")
    parser.add_argument("video", type=Path, help="The recording it was tracked from.")
    parser.add_argument("--out", type=Path, default=None, help="Where the .npz goes.")
    parser.add_argument("--scope", choices=review.SCOPES, default="rallies",
                        help="Padded rallies only (default) or the whole tracked range.")
    parser.add_argument("--pose-hz", type=float, default=15.0,
                        help="Pose frames per second (default 15).")  # fmt: skip
    return parser


def main(argv: list[str] | None = None) -> int:
    """Computes the skeleton and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status (see the module docstring).
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    out = args.out or default_out(args.session)
    if not output_allowed(out):
        print("error: write the skeleton outside the repository, or under data/media/ "
              "(it is derived from personal footage).", file=sys.stderr)  # fmt: skip
        return 2
    if not args.video.is_file():
        print(f"error: no such video: {args.video}", file=sys.stderr)
        return 2
    try:
        session = load_session(args.session)
        problems = check_video(session, media.probe(args.video))
        if problems:
            raise review.PracticeReviewError(
                "This is not the tracked recording: " + "; ".join(problems) + "."
            )
        fps = float((session.get("video") or {}).get("nominal_fps") or 30.0)
        every = max(1, round(fps / args.pose_hz)) if args.pose_hz > 0 else 1
        print(f"[pose 0%] Loading the pose model for {args.video.name}.", flush=True)
        estimator = load_pose_estimator()
        track = review.build_pose_track(
            session,
            lambda video, start, end, width: default_frames(video, start, end, width, every),
            estimator,
            args.video,
            pose_hz=args.pose_hz,
            scope=args.scope,
            progress=lambda line: print(line, flush=True),
        )
        review.save_pose_track(out, track)
    except models.ModelError as error:
        print(f"error: the pose model could not be loaded: {error}", file=sys.stderr)
        return 2
    except (media.MediaError, video_stage.VideoError) as error:
        print(f"error: the video could not be read: {error}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    seconds = f"{track.seconds / track.runs:.3f} s a pose" if track.runs else "no pose run"
    print(
        f"[done 100%] {out.name}: {len(track.pts)} pose frames over {len(track.spans)} "
        f"stretch(es); the player found in {track.found} of {track.runs} runs, "
        f"{track.no_box} without a tracked box; {seconds}.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
