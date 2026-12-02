"""Where a tracking run's time goes: per-stage wall and CPU time per chunk.

A full match takes the better part of a night, and "it is slow" is not
something to tune against. `StageClock` adds up wall time
(`time.perf_counter`) and process CPU time (`time.process_time`) for each
named stage of a chunk - decode, players, the ball detector, linking,
audio, events, poses, the checkpoint and candidate saves - and
`chunk_timing` turns that into one JSON-ready record per chunk, written
next to the chunk's checkpoint (`chunk_NNNN_timing.json`).
`summarize` adds every chunk's record up into the run's totals and
seconds per minute of video (`timing_summary.json`).

What the figures are, honestly:

* Wall time is exact. Stages are timed one after another, never nested,
  so they add up; what was not inside any stage is `unaccounted`.
* CPU time is the whole process's (every thread, onnxruntime's and
  OpenCV's included), not the stage's own thread. On Windows the process
  clock ticks every ~15.6 ms, so a per-frame stage's CPU figure is a sum
  of many coarse readings - right on average over a chunk, not per frame.
* Peak memory is the process's peak working set so far (not the chunk's
  own), read with one cheap system call; None where it cannot be read.

Nothing here logs per frame or changes what is tracked.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TIMING_FORMAT = 1
# The stages a chunk is timed in, in the order they happen.
STAGES = (
    "calibration",
    "decode",
    "players",
    "scene",
    "ball_detector",
    "linking",
    "audio",
    "events",
    "poses",
    "candidates_save",
    "checkpoint_save",
)
# Environment variables that set how many threads numeric libraries use.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ORT_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
)


class _Span:
    """A reusable `with` block that adds its time to one stage (internal)."""

    __slots__ = ("_clock", "_name", "_wall", "_cpu")

    def __init__(self, clock: StageClock, name: str) -> None:
        """Binds the span to its clock and stage.

        Args:
            clock: The clock to add to.
            name: The stage.
        """
        self._clock, self._name = clock, name
        self._wall = self._cpu = 0.0

    def __enter__(self) -> _Span:
        """Starts timing."""
        self._wall, self._cpu = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Stops timing and adds the time to the stage, even on an error."""
        self._clock.add(
            self._name, time.perf_counter() - self._wall, time.process_time() - self._cpu
        )


class StageClock:
    """Adds up wall and CPU seconds per named stage.

    Attributes:
        wall: Stage name to wall-clock seconds.
        cpu: Stage name to process CPU seconds.
        started: `perf_counter` reading when the clock was made.
        started_cpu: `process_time` reading when the clock was made.
    """

    def __init__(self) -> None:
        """Starts a clock with every stage at zero."""
        self.wall: dict[str, float] = {}
        self.cpu: dict[str, float] = {}
        self._spans: dict[str, _Span] = {}
        self.started = time.perf_counter()
        self.started_cpu = time.process_time()

    def add(self, name: str, wall: float, cpu: float) -> None:
        """Adds time to a stage.

        Args:
            name: The stage.
            wall: Wall-clock seconds.
            cpu: Process CPU seconds.
        """
        self.wall[name] = self.wall.get(name, 0.0) + wall
        self.cpu[name] = self.cpu.get(name, 0.0) + cpu

    def stage(self, name: str) -> _Span:
        """A `with` block timing one stretch of a stage.

        Args:
            name: The stage.

        Returns:
            A reusable context manager (one per stage, so a per-frame
            stage costs no allocation).
        """
        span = self._spans.get(name)
        if span is None:
            span = self._spans[name] = _Span(self, name)
        return span

    def timed_iter(self, name: str, items: Iterable[Any]) -> Iterator[Any]:
        """Wraps an iterable so the time spent producing each item is a stage.

        Only `next()` is timed - what the caller does with an item is not -
        so wrapping the frame reader times decoding alone.

        Args:
            name: The stage, e.g. "decode".
            items: The iterable.

        Yields:
            Its items, unchanged.
        """
        iterator = iter(items)
        span = self.stage(name)
        while True:
            with span:
                try:
                    item = next(iterator)
                except StopIteration:
                    return
            yield item

    def elapsed(self) -> tuple[float, float]:
        """Wall and CPU seconds since the clock was made.

        Returns:
            (wall, cpu).
        """
        return time.perf_counter() - self.started, time.process_time() - self.started_cpu


def peak_rss() -> tuple[int | None, str | None]:
    """The process's peak resident memory so far, read cheaply.

    Windows: `GetProcessMemoryInfo`'s PeakWorkingSetSize (ctypes, no
    psutil needed). Elsewhere: `resource.getrusage`'s ru_maxrss.

    Returns:
        (bytes, how it was read), or (None, None) when it cannot be read.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            kernel = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_Counters),
                wintypes.DWORD,
            ]
            ok = psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            if not ok:
                return None, None
            return int(counters.PeakWorkingSetSize), "GetProcessMemoryInfo.PeakWorkingSetSize"
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS bytes.
        scale = 1 if sys.platform == "darwin" else 1024
        return int(peak) * scale, "getrusage.ru_maxrss"
    except Exception as error:  # noqa: BLE001 - memory is a nice-to-have, never fatal
        logger.debug("Peak memory could not be read: %s", error)
        return None, None


def thread_settings() -> dict:
    """The thread-count environment the run ran under.

    Returns:
        Each of `THREAD_VARIABLES` (None when unset) and `cpu_count`.
    """
    found: dict[str, Any] = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    found["cpu_count"] = os.cpu_count()
    return found


def onnx_providers(detector: Any, depth: int = 4) -> list[str] | None:
    """The onnxruntime execution providers a ball detector's sessions use.

    Looks through the detector's own parts (a hybrid's learned half, a
    model's coarse and fine stages, their sessions) for anything with
    `get_providers()`. A classic detector has none.

    Args:
        detector: The ball detector.
        depth: How deep to look.

    Returns:
        The providers in the order found, without repeats, or None when
        no onnxruntime session was found.
    """
    found: list[str] = []
    seen: set[int] = set()

    def visit(thing: Any, left: int) -> None:
        """Collects providers from one object and its parts."""
        if thing is None or id(thing) in seen or left < 0:
            return
        seen.add(id(thing))
        getter = getattr(thing, "get_providers", None)
        if callable(getter):
            try:
                for name in getter():
                    if str(name) not in found:
                        found.append(str(name))
            except Exception:  # noqa: BLE001 - a stand-in session may not answer
                pass
            return
        for attribute in ("_learned", "_classic", "_model", "model", "coarse", "fine", "session"):
            part = getattr(thing, attribute, None)
            if part is not None and not isinstance(part, (str, int, float, bytes)):
                visit(part, left - 1)

    try:
        visit(detector, depth)
    except Exception as error:  # noqa: BLE001 - never let reporting break a run
        logger.debug("Could not read the ball detector's providers: %s", error)
        return None
    return found or None


def chunk_timing(
    clock: StageClock,
    *,
    index: int,
    window: Mapping,
    frames_decoded: int,
    frames_owned: int,
    ball_detector: str | None = None,
    providers: Sequence[str] | None = None,
    candidates: Mapping | None = None,
) -> dict:
    """One chunk's timing record, JSON-ready.

    Args:
        clock: The chunk's clock, every stage done.
        index: The chunk's index.
        window: Its `ChunkWindow.to_dict()`.
        frames_decoded: Frames the frame reader produced for its read
            window (overlap included).
        frames_owned: Of those, the frames in the stretch it owns.
        ball_detector: The ball detector's name.
        providers: onnxruntime providers in use, or None.
        candidates: Counts and size of the candidate sidecar, or None.

    Returns:
        The record: per-stage {"wall", "cpu"}, totals, what was not inside
        any stage, frames, memory, threads and providers.
    """
    wall, cpu = clock.elapsed()
    names = [name for name in STAGES if name in clock.wall]
    names += sorted(name for name in clock.wall if name not in STAGES)
    stages = {
        name: {"wall": round(clock.wall[name], 6), "cpu": round(clock.cpu[name], 6)}
        for name in names
    }
    peak, how = peak_rss()
    return {
        "format": TIMING_FORMAT,
        "chunk": index,
        "window": dict(window),
        "video_seconds": float(window["end"]) - float(window["start"]),
        "read_seconds": float(window["read_end"]) - float(window["read_start"]),
        "frames_decoded": frames_decoded,
        "frames_owned": frames_owned,
        "stages": stages,
        "total": {"wall": round(wall, 6), "cpu": round(cpu, 6)},
        "unaccounted": {
            "wall": round(wall - sum(clock.wall.values()), 6),
            "cpu": round(cpu - sum(clock.cpu.values()), 6),
        },
        "peak_rss_bytes": peak,
        "peak_rss_source": how,
        "ball_detector": ball_detector,
        "onnx_providers": None if providers is None else list(providers),
        "threads": thread_settings(),
        "candidates": None if candidates is None else dict(candidates),
        "cpu_clock_note": (
            "CPU is the whole process's (all threads); on Windows it ticks every ~15.6 ms, "
            "so per-frame stages are summed from coarse readings."
        ),
    }


def summarize(records: Sequence[Mapping]) -> dict | None:
    """Adds chunk timing records up into a run's.

    Args:
        records: Chunk records from `chunk_timing`.

    Returns:
        Totals per stage, the whole run's wall and CPU time, video
        seconds covered, seconds per minute of video (per stage and in
        total), frames decoded and the highest peak memory seen; None
        when there are no records.
    """
    if not records:
        return None
    stages: dict[str, dict[str, float]] = {}
    for record in records:
        for name, spent in record.get("stages", {}).items():
            total = stages.setdefault(name, {"wall": 0.0, "cpu": 0.0})
            total["wall"] += float(spent.get("wall", 0.0))
            total["cpu"] += float(spent.get("cpu", 0.0))
    ordered = [name for name in STAGES if name in stages]
    ordered += sorted(name for name in stages if name not in STAGES)
    video = sum(float(r.get("video_seconds", 0.0)) for r in records)
    wall = sum(float(r.get("total", {}).get("wall", 0.0)) for r in records)
    cpu = sum(float(r.get("total", {}).get("cpu", 0.0)) for r in records)
    minutes = video / 60.0
    peaks = [r["peak_rss_bytes"] for r in records if r.get("peak_rss_bytes") is not None]

    def per_minute(seconds: float) -> float | None:
        """Seconds of work per minute of video."""
        return round(seconds / minutes, 3) if minutes > 0 else None

    return {
        "format": TIMING_FORMAT,
        "chunks": len(records),
        "chunk_indexes": sorted(int(r.get("chunk", -1)) for r in records),
        "video_seconds": round(video, 3),
        "frames_decoded": sum(int(r.get("frames_decoded", 0)) for r in records),
        "total": {"wall": round(wall, 3), "cpu": round(cpu, 3)},
        "seconds_per_video_minute": {"wall": per_minute(wall), "cpu": per_minute(cpu)},
        "stages": {
            name: {
                "wall": round(stages[name]["wall"], 3),
                "cpu": round(stages[name]["cpu"], 3),
                "wall_per_video_minute": per_minute(stages[name]["wall"]),
            }
            for name in ordered
        },
        "peak_rss_bytes": max(peaks) if peaks else None,
        "ball_detectors": sorted(
            {str(r["ball_detector"]) for r in records if r.get("ball_detector")}
        ),
        "onnx_providers": sorted({p for r in records for p in (r.get("onnx_providers") or ())})
        or None,
        "threads": records[-1].get("threads"),
    }


def summary_line(summary: Mapping | None) -> str:
    """One printable line for a run's timing summary.

    Args:
        summary: From `summarize`, or None.

    Returns:
        "Timing: ..." with chunks, video minutes, wall time, seconds per
        video minute and each stage's share; a short line when nothing
        was timed.
    """
    if not summary:
        return "Timing: no chunk timing was recorded."
    minutes = summary["video_seconds"] / 60.0
    rate = summary["seconds_per_video_minute"]["wall"]
    parts = ", ".join(f"{name} {spent['wall']:.0f}s" for name, spent in summary["stages"].items())
    peak = summary.get("peak_rss_bytes")
    memory = f"; peak RSS {peak / 2**20:.0f} MB" if peak else ""
    pace = f" ({rate:.1f} s per video minute)" if rate is not None else ""
    return (
        f"Timing: {summary['chunks']} chunk(s), {minutes:.1f} video min in "
        f"{summary['total']['wall']:.0f}s wall / {summary['total']['cpu']:.0f}s CPU{pace}: "
        f"{parts}{memory}."
    )


def write_json(path: Path, data: Mapping) -> None:
    """Writes JSON atomically (temp file, then `os.replace`).

    Args:
        path: Where.
        data: JSON-ready data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def read_records(paths: Iterable[Path]) -> list[dict]:
    """Reads chunk timing records, skipping any that cannot be read.

    Args:
        paths: The files.

    Returns:
        The records, in the order given.
    """
    records = []
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("Timing file %s is unreadable (%s); left out.", path, error)
            continue
        if isinstance(data, dict) and data.get("format") == TIMING_FORMAT:
            records.append(data)
    return records
