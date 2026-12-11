"""CLI: degrade short clips of a recording on purpose, track them, and score what changed.

The tracker was tuned on one match - one court, daylight, one camera
position. Until real footage in other conditions exists, this bench makes
that one recording worse in named, controlled ways (`tracking.perturb`)
and measures how the tracker's output changes against the unperturbed run
of the same clip, and whether the tracker *says* it is weaker
(`tracking.robustness`). The source video is only read; every clip,
checkpoint and staged file goes under `--out`, which should be outside
the repository (footage never belongs in it).

Usage:
    # 1. Cheap first: calibration and conditions only, no tracking (minutes).
    python scripts/robustness_bench.py calsweep "full_match_video (1).mp4" \\
        --window A=5258:5298 --window B=450:500 --out C:/rally-ai-robustness

    # 2. Make the degraded clips (seconds to minutes each).
    python scripts/robustness_bench.py make "full_match_video (1).mp4" \\
        --window A=5258:5298 --out C:/rally-ai-robustness [--variants night,clay]

    # 3. Track each clip, one at a time (minutes each; waits for free memory).
    python scripts/robustness_bench.py run "full_match_video (1).mp4" \\
        --window A=5258:5298 --out C:/rally-ai-robustness [--variants ...]

    # 4. Score every finished run and write the report.
    python scripts/robustness_bench.py score "full_match_video (1).mp4" \\
        --window A=5258:5298 --out C:/rally-ai-robustness \\
        --reference export.xlsx --clock-offset 1.99

Clips keep the source's clock: a clip of 5258-5298s has timestamps
5258-5298s (`-output_ts_offset`), so its shots compare with the source's
directly. The unperturbed run (`original`) tracks the source itself with
`--start/--end`; `identity` re-encodes the clip through the bench with no
change, which measures the bench's own noise floor. Every run uses
`--no-pose` (strokes from the ball alone) so the runs are comparable and
cheap; pose is not under test here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import import footage  # noqa: E402
from swingvision_import.raw import RawShotRow  # noqa: E402
from tracking import calibrate, conditions, evaluate, perturb, robustness  # noqa: E402
from tracking import court as court_stage  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.ball import SceneSampler  # noqa: E402
from tracking.config import RetrainingConfig, TrackerConfig  # noqa: E402

ORIGINAL = "original"
IDENTITY = "identity"
LOOSE_TOLERANCE = 0.5
HOST, GUEST = "Tamsin Vale", "Opponent"
TRACK_ARGS = [
    "--host", HOST, "--guest", GUEST, "--host-starts", "near", "--result", "W",
    "--date", "2026-08-21", "--first-server", "1=me", "--no-pose",
]  # fmt: skip
CALSWEEP_SEVERITIES = (0.5, 1.0, 1.5, 2.0)


@dataclass(frozen=True)
class Window:
    """A stretch of the source to degrade.

    Attributes:
        name: Short label, used as a folder name.
        start: First second, on the source's clock.
        end: Last second.
    """

    name: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        """Seconds long."""
        return self.end - self.start


def parse_window(value: str) -> Window:
    """argparse type for NAME=START:END.

    Args:
        value: e.g. "A=5258:5298".

    Returns:
        The window.

    Raises:
        argparse.ArgumentTypeError: If it is not in that form, or empty.
    """
    name, _, span = value.partition("=")
    low, _, high = span.partition(":")
    try:
        window = Window(name.strip(), float(low), float(high))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected NAME=START:END, got {value!r}") from error
    if not window.name or not window.name.isalnum() or window.end <= window.start:
        raise argparse.ArgumentTypeError(f"expected NAME=START:END with START < END: {value!r}")
    return window


def chosen_variants(names: str | None) -> list[perturb.Perturbation]:
    """The variants asked for, in the standard order.

    Args:
        names: Comma-separated names, "all", or None for all.

    Returns:
        The perturbations.

    Raises:
        SystemExit: On an unknown name.
    """
    if not names or names == "all":
        return list(perturb.STANDARD_VARIANTS.values())
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in perturb.STANDARD_VARIANTS and n != ORIGINAL]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; known: {list(perturb.STANDARD_VARIANTS)}")
    return [perturb.STANDARD_VARIANTS[n] for n in wanted if n != ORIGINAL]


def variant_dir(out: Path, window: Window, name: str) -> Path:
    """Where one variant's clip, checkpoints, staged match and logs live."""
    return out / window.name / name


# --------------------------------------------------------------------------
# Making clips
# --------------------------------------------------------------------------


def encoder_args(perturbation: perturb.Perturbation, start: float) -> list[str]:
    """The x264/AAC output options every clip shares.

    Args:
        perturbation: Supplies the CRF.
        start: The source time of the clip's first frame, kept as its
            timestamp offset.

    Returns:
        ffmpeg output options.
    """
    return [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(perturbation.crf),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-output_ts_offset", f"{start:.6f}",
    ]  # fmt: skip


def ffmpeg_only_command(
    exe: str,
    source: Path,
    window: Window,
    perturbation: perturb.Perturbation,
    fps: float,
    out: Path,
) -> list[str]:
    """One ffmpeg call for a variant that needs no per-frame Python.

    Args:
        exe: ffmpeg.
        source: The source recording.
        window: The stretch.
        perturbation: Resolution, frame rate, drops, compression, audio.
        fps: The source's nominal frame rate.
        out: The clip to write.

    Returns:
        The command.
    """
    filters = []
    timing: list[str] = []
    if perturbation.drop_runs:
        frames = int(round(window.duration * fps))
        plan = perturb.drop_plan(
            frames,
            perturbation.drop_runs,
            perturbation.drop_max_frames,
            np.random.default_rng(perturbation.seed),
            perturbation.drop_min_frames,
        )
        filters.append(f"select='{perturb.select_expression(plan)}'")
        timing = ["-fps_mode", "passthrough"]
    else:
        filters.append(f"fps={perturbation.fps or fps:g}")
    if perturbation.height is not None:
        filters.append(f"scale=-2:{perturbation.height}:flags=area")
    command = [exe, "-hide_banner", "-loglevel", "error", "-y"]
    command += ["-ss", f"{window.start:.6f}", "-t", f"{window.duration:.6f}", "-i", str(source)]
    command += ["-map", "0:v:0"] + (["-map", "0:a:0?"] if perturbation.audio else ["-an"])
    command += ["-vf", ",".join(filters), *timing, *encoder_args(perturbation, window.start)]
    return command + [str(out)]


def make_clip(
    source: Path, info: video_stage.VideoInfo, window: Window, perturbation, out: Path
) -> dict:
    """Writes one degraded clip.

    Args:
        source: The source recording (read only).
        info: Its header.
        window: The stretch.
        perturbation: What to do to it.
        out: The clip to write.

    Returns:
        A description: the variant, its size and how long it took.

    Raises:
        ValueError: For a variant mixing per-frame work with frame-timing
            changes, which this bench does not combine.
        subprocess.CalledProcessError: When ffmpeg fails.
    """
    exe = footage.ffmpeg_exe()
    began = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = float(info.nominal_fps or 60.0)
    if not perturbation.needs_frames:
        subprocess.run(
            ffmpeg_only_command(exe, source, window, perturbation, fps, out),
            check=True,
            capture_output=True,
        )
    else:
        if perturbation.drop_runs or perturbation.fps:
            raise ValueError("per-frame variants keep the source frame rate in this bench")
        _pipe_clip(exe, source, info, window, perturbation, fps, out)
    return {
        "variant": perturbation.name,
        "clip": str(out),
        "bytes": out.stat().st_size,
        "seconds": round(time.perf_counter() - began, 1),
    }


def _pipe_clip(exe, source, info, window, perturbation, fps, out) -> None:
    """Decodes, degrades each frame in Python, and encodes, keeping the clock."""
    width, height = info.width, info.height
    decode = [
        exe, "-hide_banner", "-loglevel", "error",
        "-ss", f"{window.start:.6f}", "-t", f"{window.duration:.6f}", "-i", str(source),
        "-map", "0:v:0", "-vf", f"fps={fps:g}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]  # fmt: skip
    out_w, out_h = robustness.output_size(perturbation, (width, height))
    encode = [
        exe, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}",
        "-framerate", f"{fps:g}", "-i", "-",
    ]  # fmt: skip
    if perturbation.audio:
        encode += ["-ss", f"{window.start:.6f}", "-t", f"{window.duration:.6f}"]
        encode += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?"]
    else:
        encode += ["-map", "0:v:0", "-an"]
    encode += [*encoder_args(perturbation, window.start), str(out)]
    reader = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    writer = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    rng = np.random.default_rng(perturbation.seed)
    history: deque = deque(maxlen=perturbation.blur_frames)
    size = width * height * 3
    index = 0
    try:
        while True:
            raw = reader.stdout.read(size)
            if len(raw) < size:
                break
            history.append(np.frombuffer(raw, np.uint8).reshape(height, width, 3))
            image = perturbation.apply(list(history), index / fps, window.duration, rng)
            writer.stdin.write(np.ascontiguousarray(image).tobytes())
            index += 1
    finally:
        reader.stdout.close()
        reader.wait()
        writer.stdin.close()
        error = writer.stderr.read().decode(errors="replace")
        writer.wait()
    if writer.returncode != 0 or index == 0:
        raise subprocess.CalledProcessError(writer.returncode or 1, encode, stderr=error)


# --------------------------------------------------------------------------
# Running the tracker
# --------------------------------------------------------------------------


def free_mb() -> float:
    """Physical memory available to a new process, MB."""
    import psutil

    return psutil.virtual_memory().available / 2**20


def wait_for_memory(minimum_mb: float, patience_s: float, poll_s: float = 30.0) -> float:
    """Waits until enough memory is free, so one run never starves another job.

    Args:
        minimum_mb: Memory to wait for.
        patience_s: Longest wait.
        poll_s: Seconds between checks.

    Returns:
        The memory free when the wait ended.

    Raises:
        RuntimeError: If it never became free.
    """
    deadline = time.monotonic() + patience_s
    while True:
        available = free_mb()
        if available >= minimum_mb:
            return available
        if time.monotonic() > deadline:
            raise RuntimeError(f"only {available:.0f} MB free after waiting; need {minimum_mb:.0f}")
        print(f"  {available:.0f} MB free; waiting for {minimum_mb:.0f} MB", flush=True)
        time.sleep(poll_s)


def track_command(
    clip: Path,
    folder: Path,
    window: Window,
    perturbation,
    original: bool,
    ball_detector: str | None = None,
) -> list[str]:
    """The track_match.py command for one variant.

    Args:
        clip: The video to track.
        folder: The variant's folder.
        window: The stretch (passed as --start/--end for the original).
        perturbation: Supplies a chunk length override; None for the
            original.
        original: Whether this is the unperturbed source itself.
        ball_detector: Passed as --ball-detector; the tracker's own default
            when None. Every run of one bench should use the same one.

    Returns:
        The command.
    """
    command = [sys.executable, "-u", str(_REPO_ROOT / "scripts" / "track_match.py"), str(clip)]
    command += TRACK_ARGS
    command += ["--pending-dir", str(folder / "pending"), "--work-dir", str(folder / "work")]
    if original:
        command += ["--start", f"{window.start:g}", "--end", f"{window.end:g}"]
    if perturbation is not None and perturbation.chunk_seconds:
        command += ["--chunk-seconds", f"{perturbation.chunk_seconds:g}"]
    if ball_detector:
        command += ["--ball-detector", ball_detector]
    return command


def clip_path(out: Path, window: Window, perturbation: perturb.Perturbation) -> Path:
    """The clip a variant tracks: its own, or the one it borrows (`clip_of`)."""
    name = perturbation.clip_of or perturbation.name
    return variant_dir(out, window, name) / f"{name}.mp4"


def write_keypoints(
    out: Path, window: Window, perturbation: perturb.Perturbation, size, folder: Path
) -> Path | None:
    """Writes the court keypoints a person would mark on this variant's clip.

    They are the unperturbed run's calibration carried through the
    variant's geometry (`robustness.true_image_points`) - only those
    inside the frame, and never the far baseline's, which from this
    camera sits behind the net tape where nobody could click it.

    Returns:
        The keypoints file, or None when the original run is not staged.
    """
    record = staged_record(variant_dir(out, window, ORIGINAL))
    if record is None:
        return None
    homography = np.asarray(record["tracking"]["calibration"]["homography"])
    template = court_stage.court_template()
    names = [n for n in template.keypoints if not n.startswith("far_baseline")]
    marks = np.array([template.keypoints[n] for n in names])
    source = perturb.STANDARD_VARIANTS.get(perturbation.clip_of or "", perturbation)
    pixels = robustness.true_image_points(homography, marks, source, 0.0, window.duration, size)
    width, height = robustness.output_size(source, size)
    points = {
        n: [round(float(x), 2), round(float(y), 2)]
        for n, (x, y) in zip(names, pixels)
        if 0 <= x < width and 0 <= y < height
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "keypoints.json"
    path.write_text(json.dumps({"points": points, "image_size": [width, height]}), "utf-8")
    return path


def run_tracker(command: list[str], folder: Path, label: str = "run") -> dict:
    """Runs one tracking job to completion, watching its memory.

    Args:
        command: The track_match.py command.
        folder: Where its log and run summary go.
        label: "run" (`track.log`, `run.json`) or "restage" (`restage.log`,
            `restage.json`, so a re-stage keeps the tracking run's numbers).

    Returns:
        Exit code, wall seconds and peak resident memory (MB, the job
        and its ffmpeg children).
    """
    import psutil

    folder.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    peak = 0.0
    log_name = "track.log" if label == "run" else f"{label}.log"
    with open(folder / log_name, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        watched = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                rss = watched.memory_info().rss + sum(
                    child.memory_info().rss for child in watched.children(recursive=True)
                )
                peak = max(peak, rss / 2**20)
            except psutil.Error:
                pass
            time.sleep(1.0)
    summary = {
        "command": command,
        "exit_code": process.returncode,
        "wall_seconds": round(time.perf_counter() - began, 1),
        "peak_mb": round(peak),
    }
    (folder / f"{label}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def staged_record(folder: Path) -> dict | None:
    """The variant's staged match as a dict, or None when nothing was staged."""
    found = sorted((folder / "pending").glob("*.json")) if (folder / "pending").exists() else []
    if not found:
        return None
    return json.loads(found[0].read_text(encoding="utf-8"))


def tracker_rows(record: dict) -> list[RawShotRow]:
    """The tracker's shot rows from a staged match."""
    return [RawShotRow(**row) for row in (record.get("tracking") or {}).get("shots") or []]


def compare_runs(
    baseline: list[RawShotRow],
    rows: list[RawShotRow],
    window: Window,
    offset: float = 0.0,
    tolerance: float = 0.15,
) -> tuple[dict, dict]:
    """Scores one run's rows against a reference's over the window.

    Args:
        baseline: The reference rows (the unperturbed run, or an export).
        rows: The degraded run's rows.
        window: The stretch scored.
        offset: Added to the reference's times.
        tolerance: Shot pairing tolerance, seconds. 0.15s is
            `eval_tracker`'s; `LOOSE_TOLERANCE` asks only whether the hit
            was found at all, since two runs of the tracker on nearly the
            same pixels time the same hit up to ~0.5s apart.

    Returns:
        (the shot comparison as a dict, point-alignment tallies).
    """
    shots = evaluate.compare_shots(
        baseline,
        rows,
        reference_host=HOST,
        tracker_host=HOST,
        clock_offset=offset,
        tolerance=tolerance,
        serve_tolerance=max(0.3, tolerance),
        window=(window.start, window.end),
    )
    span = (window.start, window.end)
    ref, _ = evaluate.point_spans(
        evaluate.in_window(baseline, *span, offset), HOST, offset, tracker=offset == 0.0
    )
    ours, _ = evaluate.point_spans(evaluate.in_window(rows, *span, 0.0), HOST, tracker=True)
    groups = robustness.tally_groups(evaluate.align_points(ref, ours))
    return shots.to_dict(), groups


def last_chunk_homography(record: dict) -> np.ndarray | None:
    """The calibration the run's last chunk was tracked with, from its checkpoint.

    The staged match keeps only the run's first calibration; a chunk that
    re-calibrated after the camera moved keeps its own in the checkpoint.

    Returns:
        The homography, or None when there is no readable checkpoint.
    """
    tracking = record.get("tracking") or {}
    run = tracking.get("run") or {}
    chunks = run.get("chunks") or []
    if not run.get("work_folder") or not chunks:
        return None
    from tracking.pipeline import CheckpointStore

    try:
        chunk = CheckpointStore(Path(run["work_folder"])).load_chunk(len(chunks) - 1)
    except Exception:  # noqa: BLE001 - a missing or stale checkpoint just means unmeasured
        return None
    if chunk is None or chunk.calibration is None:
        return None
    return np.asarray(chunk.calibration.homography)


def run_calibration_error(record: dict, base: dict, perturbation, window: Window, size):
    """The run's calibration against the court's true position.

    "start" scores the run's own calibration at the clip's start; "end"
    scores the calibration the last chunk actually used (a re-calibration,
    if one was adopted) at the clip's end - where, for a moving camera, a
    calibration that never followed it is furthest off.

    Returns:
        {"start": ..., "end": ...} `CalibrationError`s (None where unmeasured).
    """
    found = np.asarray((record.get("tracking") or {}).get("calibration", {}).get("homography"))
    truth = np.asarray(base["homography"])
    if found.shape != (3, 3) or truth.shape != (3, 3):
        return {"start": None, "end": None}
    last = last_chunk_homography(record)
    used = {"start": found, "end": found if last is None else last}
    return {
        label: robustness.calibration_error(
            used[label], truth, perturbation, t, window.duration, size
        )
        for label, t in (("start", 0.0), ("end", window.duration))
    }


def baseline_for(name: str, staged: dict[str, dict]) -> str:
    """Which run a variant is compared with.

    Clips pass through the bench's own decode and encode; the source does
    not. So every clip is compared with `identity` (the same path with no
    change) when it is staged, which cancels the bench's own effect; the
    original and identity themselves are compared with the original.

    Args:
        name: The variant.
        staged: Variant name -> its staged match, for those staged.

    Returns:
        The baseline variant's name.
    """
    if name in (ORIGINAL, IDENTITY) or IDENTITY not in staged:
        return ORIGINAL
    return IDENTITY


def score_window(args, window: Window, size, reference_rows) -> list[dict]:
    """Scores every finished run of one window.

    Returns:
        One result dict per variant, the original first.
    """
    names = [ORIGINAL] + [p.name for p in chosen_variants(args.variants)]
    staged = {n: r for n in names if (r := staged_record(variant_dir(args.out, window, n)))}
    if ORIGINAL not in staged:
        raise SystemExit(f"no unperturbed run staged for window {window.name}: run it first")
    base_cal = staged[ORIGINAL]["tracking"]["calibration"]
    original_rows = tracker_rows(staged[ORIGINAL])
    results = []
    verdicts: dict[str, robustness.Verdict] = {}
    for name in names:
        folder = variant_dir(args.out, window, name)
        perturbation = perturb.STANDARD_VARIANTS.get(name) or perturb.Perturbation(
            ORIGINAL, "The source itself, tracked with --start/--end."
        )
        run = _read_json(folder / "run.json")
        if run is None:
            continue
        record = staged.get(name)
        error = None
        if record is None:
            log = folder / "track.log"
            text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            error = text[-2000:]
        warnings = robustness.read_warnings(record, error)
        base_name = baseline_for(name, staged)
        baseline = tracker_rows(staged[base_name])
        in_window = evaluate.in_window(baseline, window.start, window.end, 0.0)
        result = {
            "window": window.name,
            "variant": name,
            "description": perturbation.description,
            "run": run,
            "warnings": warnings.to_dict(),
            "baseline": base_name,
            "baseline_shots": len(in_window),
        }
        calibration = None
        if record is not None:
            rows = tracker_rows(record)
            strict, groups = compare_runs(baseline, rows, window)
            loose, _ = compare_runs(baseline, rows, window, tolerance=LOOSE_TOLERANCE)
            errors = run_calibration_error(record, base_cal, perturbation, window, size)
            calibration = errors["end"] if perturbation.moves_camera else errors["start"]
            result["vs_baseline"] = {"shots": strict, "shots_loose": loose, "points": groups}
            if base_name != ORIGINAL:
                vs_original, original_groups = compare_runs(
                    original_rows, rows, window, tolerance=LOOSE_TOLERANCE
                )
                result["vs_original"] = {"shots_loose": vs_original, "points": original_groups}
            result["calibration_error"] = {
                k: None if v is None else v.to_dict() for k, v in errors.items()
            }
            result["tracker_shots"] = len(evaluate.in_window(rows, window.start, window.end, 0.0))
            if reference_rows is not None:
                ref_shots, ref_groups = compare_runs(
                    reference_rows, rows, window, offset=args.clock_offset
                )
                result["vs_export"] = {"shots": ref_shots, "points": ref_groups}
            measures = robustness.measures_from(loose, groups, calibration, strict)
        else:
            measures = robustness.Measures()
        base_verdict = verdicts.get(base_name)
        verdict = robustness.judge(
            perturbation,
            measures,
            warnings,
            baseline_shots=len(in_window),
            baseline=robustness.read_warnings(staged[base_name]),
            # A baseline that lost something itself and said so passes
            # that warning on: every variant inherits its loss.
            baseline_said=(
                base_verdict.told if base_verdict is not None and base_verdict.degraded else ()
            ),
        )
        verdicts[name] = verdict
        result["measures"] = measures.to_dict()
        result["verdict"] = verdict.to_dict()
        results.append(result)
    return results


def _read_json(path: Path) -> dict | None:
    """Reads a JSON file, None when it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pct(ratio) -> str:
    """A (hits, total) dict or pair as "7/9 78%"."""
    if not ratio:
        return "-"
    hits, total = (ratio["hits"], ratio["total"]) if isinstance(ratio, dict) else ratio
    return f"{hits}/{total}" + (f" {hits / total:.0%}" if total else "")


def report_rows(results: list[dict]) -> list[str]:
    """The results as markdown table rows, one per variant.

    Shot measures are against the row's baseline (`baseline_for`): found
    at all (0.5s) first, then timed alike (0.15s).

    Args:
        results: `score_window` output.

    Returns:
        Lines: header, separator, rows.
    """
    lines = [
        "| variant | vs | staged | court err start/end (px @1080p) | setup | "
        "found rec / prec (0.5s) | timed rec (0.15s) | near rec | far rec | serves | "
        "points 1:1 | vs export rec | warnings fired | UNDETERMINED | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        w = r["warnings"]
        compared = r.get("vs_baseline") or {}
        loose = compared.get("shots_loose") or {}
        strict = compared.get("shots") or {}
        sides = loose.get("recall_by_side") or {}
        cal = r.get("calibration_error") or {}
        shown = "/".join(
            "-" if not cal.get(k) else f"{cal[k]['max_source_px']:.1f}" for k in ("start", "end")
        )
        measures = r.get("measures") or {}
        export = ((r.get("vs_export") or {}).get("shots") or {}).get("shot_recall")
        score = w.get("setup_score")
        setup = "-" if score is None else f"{score:.0f} {w['setup_rating']}"
        lines.append(
            f"| {r['variant']} | {r.get('baseline', '-')} | {'yes' if w['staged'] else 'NO'} | "
            f"{shown} | {setup} | "
            f"{_pct(loose.get('shot_recall'))} / {_pct(loose.get('shot_precision'))} | "
            f"{_pct(strict.get('shot_recall'))} | "
            f"{_pct(sides.get('near'))} | {_pct(sides.get('far'))} | "
            f"{_pct(loose.get('serve_recall'))} | {_pct(measures.get('points_one_to_one'))} | "
            f"{_pct(export)} | {', '.join(w['fired']) or '-'} | {w.get('undetermined', '-')} | "
            f"{r['verdict']['status']} |"
        )
    return lines


# --------------------------------------------------------------------------
# The calibration sweep: no tracking at all
# --------------------------------------------------------------------------


def calsweep_window(source: Path, window: Window, severities=CALSWEEP_SEVERITIES) -> list[dict]:
    """Calibrates degraded copies of a window's calibration frames.

    The same frames `calibrate.calibrate_video` would blend at the window's
    start are degraded at each severity, blended and calibrated; the
    result is scored against the court's true position, and the court
    surface's look is compared with the conditions reference, as the
    retraining note would. Moving-camera variants are judged at the
    window's end against the start's calibration.

    Returns:
        One dict per (variant, severity).
    """
    config = TrackerConfig()
    count = config.calibration.frames_for_median
    step = config.calibration.median_span_seconds / count
    times = [window.start + k * step for k in range(count)]
    frames = [f.image for f in video_stage.frames_at(source, times)]
    tall, wide = frames[0].shape[:2]
    size = (wide, tall)
    base = calibrate.calibrate_frame(court_stage.median_frame(frames), config)
    if not base.ok:
        raise SystemExit(f"the unperturbed window {window.name} does not calibrate: {base.reason}")
    truth = base.calibration.homography
    reference = conditions.load_reference(RetrainingConfig().reference_path)
    variants = [p for p in perturb.STANDARD_VARIANTS.values() if p.needs_frames or p.height]
    variants += [perturb.Perturbation("res360", "Recorded at 640x360.", height=360)]
    out = []
    for variant in variants:
        ladder = [1.0] if not variant.needs_frames else severities
        for severity in ladder:
            p = variant.at_severity(severity) if variant.needs_frames else variant
            at = window.duration if p.moves_camera else 0.0
            rng = np.random.default_rng(p.seed)
            shot = [p.apply([f], at + k * step, max(window.duration, at + 8.1), rng)
                    for k, f in enumerate(frames)]  # fmt: skip
            result = calibrate.calibrate_frame(court_stage.median_frame(shot), config)
            row = {"window": window.name, "variant": variant.name, "severity": severity}
            row.update(_calibration_row(result, truth, p, at, window, size, config))
            row.update(_conditions_row(shot, p, truth, at, window, size, reference))
            out.append(row)
            print(json.dumps({k: row[k] for k in list(row)[:9]}), flush=True)
    return out


def _calibration_row(result, truth, p, at, window, size, config) -> dict:
    """Calibration outcome and error for one sweep entry."""
    if not result.ok:
        return {"calibrated": False, "reason": result.reason}
    cal = result.calibration
    error = robustness.calibration_error(
        cal.homography, truth, p, at, max(window.duration, at), size
    )
    advice = calibrate.setup_advice(cal.quality, config.calibration)
    return {
        "calibrated": True,
        "error_max_px_1080": None if error is None else round(error.max_source_px, 2),
        "error_median_px_1080": None if error is None else round(error.median_source_px, 2),
        "residual_px": round(cal.quality.residual_px_median, 2),
        "setup_score": cal.quality.setup_score,
        "setup_rating": advice.rating,
        "loose_fit": any(c.startswith(robustness._LOOSE_FIT) for c in advice.consequences),
        "line_bow_px": cal.quality.line_bow_px,
        "far_baseline_found": cal.quality.far_baseline_found,
        "warnings": list(cal.quality.warnings),
    }


def _conditions_row(shot, p, truth, at, window, size, reference) -> dict:
    """What the retraining note's conditions check would say about these frames.

    Samples the near half of the court, where it truly is in the degraded
    frames, exactly as `ball.SceneSampler` does with a calibration.
    """
    half, net = court_stage.DOUBLES_WIDTH_M / 2, court_stage.NET_Y_M
    corners = np.array([(-half, 0.0), (half, 0.0), (half, net), (-half, net)])
    marks = robustness.true_image_points(
        truth, corners, p, at, max(window.duration, at), size
    )
    mask = np.zeros(shot[0].shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(marks).astype(np.int32)], 1)
    sampler = SceneSampler(None, 1)
    for image in shot:
        sampler.add(image[mask > 0].reshape(-1, 1, 3))
    tall, wide = shot[0].shape[:2]
    check = conditions.compare(sampler.result(), reference, image_size=(wide, tall))
    return {
        "court_brightness": check.measures.get("brightness"),
        "chroma_distance": check.measures.get("chroma_distance"),
        "conditions": list(check.conditions),
    }


# --------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["calsweep", "make", "run", "score"])
    parser.add_argument("source", type=Path, help="The recording (only ever read).")
    parser.add_argument("--window", type=parse_window, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Outside the repository.")
    parser.add_argument("--variants", help="Comma-separated names, or all (the default).")
    parser.add_argument("--min-free-mb", type=float, default=900.0)
    parser.add_argument("--patience-s", type=float, default=3600.0)
    parser.add_argument("--force", action="store_true", help="Redo finished clips and runs.")
    parser.add_argument(
        "--restage",
        action="store_true",
        help="run: stage finished runs again from their checkpoints (seconds, no tracking), "
        "to pick up changed notes, segmentation or scoring.",
    )
    parser.add_argument("--reference", type=Path, help="A SwingVision export of the match.")
    parser.add_argument("--clock-offset", type=float, default=1.99)
    parser.add_argument(
        "--ball-detector",
        choices=["classic", "learned", "hybrid"],
        help="run: the tracker's --ball-detector for every run (its own default when omitted); "
        "classic is the cheap choice on a CPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs one bench step.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    if not args.source.is_file():
        print(f"error: no such video: {args.source}", file=sys.stderr)
        return 2
    if _REPO_ROOT in args.out.resolve().parents or args.out.resolve() == _REPO_ROOT:
        print("error: --out must be outside the repository (footage never goes in it)")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    info = video_stage.probe(args.source)
    size = (info.width, info.height)
    if args.step == "calsweep":
        rows = [row for w in args.window for row in calsweep_window(args.source, w)]
        path = args.out / "calsweep.json"
        path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
        print(f"Calibration sweep written to {path}")
        return 0
    if args.step == "make":
        for window in args.window:
            for p in chosen_variants(args.variants):
                clip = variant_dir(args.out, window, p.name) / f"{p.name}.mp4"
                if p.clip_of or (clip.exists() and not args.force):
                    continue
                print(json.dumps(make_clip(args.source, info, window, p, clip)), flush=True)
        return 0
    if args.step == "run":
        names = [ORIGINAL] + [p.name for p in chosen_variants(args.variants)]
        if args.variants and ORIGINAL not in args.variants.split(","):
            names = names[1:]
        for window in args.window:
            for name in names:
                folder = variant_dir(args.out, window, name)
                done = (folder / "run.json").exists()
                if (done and not (args.force or args.restage)) or (args.restage and not done):
                    continue
                original = name == ORIGINAL
                p = None if original else perturb.STANDARD_VARIANTS[name]
                clip = args.source if original else clip_path(args.out, window, p)
                if not clip.exists():
                    print(f"skip {window.name}/{name}: no clip (run make first)")
                    continue
                command = track_command(clip, folder, window, p, original, args.ball_detector)
                if args.restage:
                    command.append("--restage")
                elif args.force:
                    command.append("--force")  # track again, not "already staged"
                if p is not None and p.marked:
                    marks = write_keypoints(args.out, window, p, size, folder)
                    if marks is None:
                        print(f"skip {window.name}/{name}: the original run is not staged yet")
                        continue
                    command += ["--keypoints", str(marks)]
                available = wait_for_memory(args.min_free_mb, args.patience_s)
                print(f"track {window.name}/{name} ({available:.0f} MB free)", flush=True)
                summary = run_tracker(command, folder, "restage" if args.restage else "run")
                print(json.dumps({k: summary[k] for k in summary if k != "command"}), flush=True)
        return 0
    reference_rows = None
    if args.reference is not None:
        from swingvision_import.config import ImportConfig
        from swingvision_import.parse import SwingVisionParser

        export = SwingVisionParser(ImportConfig()).parse(args.reference)
        reference_rows = [replace(r, player=HOST if r.player == export.settings.host_name
                                  else GUEST) for r in export.shots]  # fmt: skip
    results = [r for w in args.window for r in score_window(args, w, size, reference_rows)]
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    lines = []
    for window in args.window:
        lines += [f"## Window {window.name} ({window.start:g}-{window.end:g}s)", ""]
        lines += report_rows([r for r in results if r["window"] == window.name]) + [""]
    (args.out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
