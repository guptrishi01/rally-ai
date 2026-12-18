"""Re-run ball linking and event detection on a tracked chunk, without the video.

Finding the ball's candidates is the expensive part of tracking (hours of
decoding and detection for a match); linking them into a path and reading
hits, bounces and net contacts from that path takes seconds. A chunk's
checkpoint keeps only the linked path (`stitch.CompactBallTrack`), so
before this every linker or event-rule experiment meant tracking again.

So each tracked chunk also leaves a **candidate sidecar** next to its
checkpoint, `chunk_NNNN_candidates.npz` (`PipelineConfig.save_candidates`,
on by default). It holds exactly what the chunk's linking and event
stages consumed that the checkpoint does not:

* every `ball.FrameCandidates` the detector produced over the chunk's
  whole read window (overlap included, since linking used it), in order,
  as flat arrays - frame number, timestamp, whether it was searched, and
  each candidate's x, y, score and extent. These are every field the
  candidate dataclasses carry, so `unpack_candidates` rebuilds them
  exactly (float64, which holds any detector's values without loss);
* the inputs the players' labelled tracks were built from (the chunk's
  own detections plus the overlap's, from the previous chunk and past its
  end - the checkpoint keeps only its own stretch), so
  `players.label_tracks` can be run again;
* the audio onsets the event rules were given. They are cached rather
  than re-read: a replay must reproduce the chunk exactly and need neither
  the video nor ffmpeg. Onsets depend on two event settings
  (`audio_min_strength`, `audio_separation_seconds`); when those have
  changed since, `replay_chunk(audio=...)` takes freshly read onsets
  (the CLI's `--reread-audio VIDEO`) and the comparison says so;
* metadata: a format number, the chunk's window, the video's checksum,
  the run's settings fingerprint, the ball detector's name and the
  settings the chunk was tracked under.

The rest - calibration, scene summary - is read from the checkpoint.

`replay_chunk` re-runs `ball.link_candidates` and the event rules with the
**current** settings and returns the hits, bounces and nets the chunk
would hand on (the same stitch-margin filter `_track_chunk` applies).
With unchanged settings it reproduces the checkpoint's exactly
(`tests/tracking/test_replay.py`). A sidecar that does not belong to the
run's checkpoint - another format, another video, another fingerprint,
another window - is refused (`SidecarMismatchError`), never half-used.

The sidecar is this program's own file in its own work folder; its player
inputs are a pickle, as the checkpoints are. Do not load one from
anywhere else.
"""

from __future__ import annotations

import io
import json
import logging
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import events as events_stage
from . import players as players_stage
from .ball import BallCandidate, BallTrack, FrameCandidates, link_candidates
from .config import TrackerConfig
from .events import AudioOnsets, BounceEvent, EventTrack, HitEvent, NetEvent
from .players import EndSwap, PlayerObservation, PlayerTracks
from .stitch import _SEGMENT_STRIDE as SEGMENT_STRIDE
from .stitch import ChunkResult, ChunkWindow, CompactBallTrack

logger = logging.getLogger(__name__)

SIDECAR_FORMAT = 1
_CANDIDATE_ARRAYS = ("frame", "pts", "searched", "count", "x", "y", "score", "extent")


class SidecarError(Exception):
    """A candidate sidecar is missing or unreadable."""


class SidecarMismatchError(SidecarError):
    """A candidate sidecar does not belong to the checkpoint it would be replayed with."""


# --------------------------------------------------------------------------
# Candidates <-> arrays
# --------------------------------------------------------------------------


def pack_candidates(frames: Sequence[FrameCandidates]) -> dict[str, np.ndarray]:
    """Flattens per-frame candidates into arrays, losing nothing.

    Args:
        frames: The candidates, in the order the detector produced them.

    Returns:
        Per frame: "frame" (int64), "pts" (float64), "searched" (bool),
        "count" (int32, candidates in that frame); per candidate, in frame
        order and best first within a frame: "x", "y", "score", "extent"
        (float64).
    """
    flat = [c for frame in frames for c in frame.candidates]
    return {
        "frame": np.array([frame.frame for frame in frames], dtype=np.int64),
        "pts": np.array([frame.pts for frame in frames], dtype=np.float64),
        "searched": np.array([frame.searched for frame in frames], dtype=bool),
        "count": np.array([len(frame.candidates) for frame in frames], dtype=np.int32),
        "x": np.array([c.xy[0] for c in flat], dtype=np.float64),
        "y": np.array([c.xy[1] for c in flat], dtype=np.float64),
        "score": np.array([c.score for c in flat], dtype=np.float64),
        "extent": np.array([c.extent for c in flat], dtype=np.float64),
    }


def unpack_candidates(arrays: Mapping[str, np.ndarray]) -> tuple[FrameCandidates, ...]:
    """Rebuilds per-frame candidates from `pack_candidates`' arrays.

    Args:
        arrays: The arrays.

    Returns:
        The `FrameCandidates`, in their original order.

    Raises:
        SidecarError: When the arrays do not fit together.
    """
    counts = np.asarray(arrays["count"], dtype=np.int64)
    total = int(counts.sum())
    if any(len(arrays[name]) != total for name in ("x", "y", "score", "extent")) or any(
        len(arrays[name]) != len(counts) for name in ("frame", "pts", "searched")
    ):
        raise SidecarError("The candidate arrays do not fit together.")
    xs, ys = arrays["x"].tolist(), arrays["y"].tolist()
    scores, extents = arrays["score"].tolist(), arrays["extent"].tolist()
    numbers, times = arrays["frame"].tolist(), arrays["pts"].tolist()
    searched = arrays["searched"].tolist()
    out, at = [], 0
    for position, count in enumerate(counts.tolist()):
        candidates = tuple(
            BallCandidate((xs[k], ys[k]), scores[k], extents[k]) for k in range(at, at + count)
        )
        at += count
        out.append(
            FrameCandidates(numbers[position], times[position], candidates, searched[position])
        )
    return tuple(out)


# --------------------------------------------------------------------------
# The sidecar
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayerInputs:
    """What one chunk's labelled player tracks were built from.

    The arguments `players.label_tracks` was called with, so it can be
    called again with the current `PlayerConfig`.

    Attributes:
        near: Near-end observations over the read window, in time order.
        far: Far-end ones.
        swaps: Every change of ends judged by then.
        detector_times: When the person detector ran.
        source: The person detector's name.
    """

    near: tuple[PlayerObservation, ...]
    far: tuple[PlayerObservation, ...]
    swaps: tuple[EndSwap, ...]
    detector_times: tuple[float, ...]
    source: str

    def label(self, config: TrackerConfig) -> PlayerTracks:
        """Builds the labelled tracks, as `_track_chunk` does.

        Args:
            config: Supplies `players`.

        Returns:
            The tracks.
        """
        return players_stage.label_tracks(
            near=self.near,
            far=self.far,
            swaps=self.swaps,
            detector_times=self.detector_times,
            source=self.source,
            config=config.players,
        )


@dataclass(frozen=True)
class CandidateSidecar:
    """One chunk's candidate sidecar, read back.

    Attributes:
        meta: Format, chunk, window, video checksum, fingerprint, ball
            detector, image size, settings and counts.
        frames: The candidates, exactly as linking consumed them.
        players: The labelled tracks' inputs.
        audio: The onsets the event rules were given, or None when there
            were none (no readable sound).
    """

    meta: dict
    frames: tuple[FrameCandidates, ...]
    players: PlayerInputs
    audio: AudioOnsets | None

    @property
    def window(self) -> ChunkWindow:
        """The chunk's window, as recorded."""
        return ChunkWindow(**self.meta["window"])


def settings_reprs(config: TrackerConfig) -> dict[str, str]:
    """The settings a replay depends on, as comparable text.

    Args:
        config: The tracker settings.

    Returns:
        repr of `ball`, `events` and `players`, and the stitch margin.
    """
    return {
        "ball": repr(config.ball),
        "events": repr(config.events),
        "players": repr(config.players),
        "stitch_margin_seconds": repr(config.pipeline.stitch_margin_seconds),
    }


def audio_settings(config: TrackerConfig) -> dict[str, float]:
    """The event settings audio onsets are found with.

    Args:
        config: The tracker settings.

    Returns:
        `audio_min_strength` and `audio_separation_seconds`.
    """
    return {
        "audio_min_strength": float(config.events.audio_min_strength),
        "audio_separation_seconds": float(config.events.audio_separation_seconds),
    }


def save_sidecar(
    path: Path,
    candidates: Mapping[str, np.ndarray],
    *,
    window: ChunkWindow,
    video_checksum: str | None,
    fingerprint: str,
    ball_source: str,
    image_size: tuple[int, int],
    players: PlayerInputs,
    audio: AudioOnsets | None,
    config: TrackerConfig,
) -> int:
    """Writes a chunk's candidate sidecar atomically.

    Args:
        path: Where (`CheckpointStore.candidates_path`).
        candidates: `pack_candidates` of everything linking consumed.
        window: The chunk's window.
        video_checksum: The video's checksum.
        fingerprint: The run's settings fingerprint (the manifest's).
        ball_source: The ball detector's name.
        image_size: (width, height) linking was given.
        players: The labelled tracks' inputs.
        audio: The onsets the event rules were given.
        config: The settings the chunk was tracked under.

    Returns:
        The file's size in bytes.
    """
    meta = {
        "format": SIDECAR_FORMAT,
        "chunk": window.index,
        "window": window.to_dict(),
        "video_checksum": video_checksum,
        "fingerprint": fingerprint,
        "ball_source": ball_source,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "settings": settings_reprs(config),
        "audio_settings": audio_settings(config),
        "audio": "none" if audio is None else "cached",
        "frames": int(len(candidates["frame"])),
        "candidates": int(len(candidates["x"])),
    }
    context = pickle.dumps(players, protocol=pickle.HIGHEST_PROTOCOL)
    arrays = {name: candidates[name] for name in _CANDIDATE_ARRAYS}
    arrays["meta"] = np.array(json.dumps(meta))
    arrays["players"] = np.frombuffer(context, dtype=np.uint8)
    # Kept in their own dtype, so the rules compare exactly the same numbers.
    arrays["audio_times"] = np.zeros(0) if audio is None else np.asarray(audio.times)
    arrays["audio_strengths"] = np.zeros(0) if audio is None else np.asarray(audio.strengths)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return len(data)


def load_sidecar(path: Path) -> CandidateSidecar:
    """Reads a candidate sidecar.

    Args:
        path: The file.

    Returns:
        The sidecar.

    Raises:
        SidecarError: When it is missing, unreadable or another format.
    """
    path = Path(path)
    if not path.is_file():
        raise SidecarError(
            f"No candidate sidecar at {path}. Only chunks tracked with "
            "PipelineConfig.save_candidates on (the default since it was added) have one; "
            "track the chunk again to make it."
        )
    try:
        with np.load(path, allow_pickle=False) as stored:
            arrays = {name: np.asarray(stored[name]) for name in stored.files}
        meta = json.loads(str(arrays["meta"]))
    except Exception as error:  # noqa: BLE001 - any unreadable file is refused the same way
        raise SidecarError(f"Candidate sidecar {path} is unreadable: {error}") from error
    if not isinstance(meta, dict) or meta.get("format") != SIDECAR_FORMAT:
        found = meta.get("format") if isinstance(meta, dict) else None
        raise SidecarMismatchError(
            f"Candidate sidecar {path.name} is format {found}; this code reads "
            f"format {SIDECAR_FORMAT}."
        )
    try:
        players = pickle.loads(arrays["players"].tobytes())  # noqa: S301 - our own file
    except Exception as error:  # noqa: BLE001
        raise SidecarError(f"Candidate sidecar {path} has unreadable player inputs.") from error
    if not isinstance(players, PlayerInputs):
        raise SidecarError(f"Candidate sidecar {path} has no player inputs.")
    audio = (
        None
        if meta.get("audio") == "none"
        else AudioOnsets(arrays["audio_times"], arrays["audio_strengths"])
    )
    return CandidateSidecar(meta, unpack_candidates(arrays), players, audio)


def check_sidecar(
    sidecar: CandidateSidecar, checkpoint: ChunkResult, manifest: Mapping | None
) -> None:
    """Refuses a sidecar that does not belong with this checkpoint.

    Args:
        sidecar: The sidecar.
        checkpoint: The chunk's checkpoint.
        manifest: The work folder's manifest.

    Raises:
        SidecarMismatchError: When the window, video checksum or settings
            fingerprint differs, or there is no manifest to check against.
    """
    meta = sidecar.meta
    if manifest is None:
        raise SidecarMismatchError(
            "The work folder has no readable manifest, so the sidecar cannot be checked "
            "against the run that made it."
        )
    problems = []
    if meta.get("window") != checkpoint.window.to_dict():
        problems.append(f"window {meta.get('window')} vs {checkpoint.window.to_dict()}")
    if meta.get("video_checksum") != manifest.get("video_checksum"):
        problems.append(
            f"video checksum {meta.get('video_checksum')} vs {manifest.get('video_checksum')}"
        )
    if meta.get("fingerprint") != manifest.get("fingerprint"):
        problems.append(
            f"tracker fingerprint {meta.get('fingerprint')} vs {manifest.get('fingerprint')}"
        )
    if problems:
        raise SidecarMismatchError(
            f"Candidate sidecar for chunk {meta.get('chunk')} does not belong to this run's "
            f"checkpoint ({'; '.join(problems)}). Track the chunk again to replace it."
        )


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    """What a chunk's linking and event rules give with the current settings.

    Attributes:
        window: The chunk's window.
        hits: Hits the chunk would hand on (within the stitch margin).
        bounces: Bounces, likewise.
        nets: Net contacts, likewise.
        ball: The linked ball track (whole read window).
        events: The event rules' full output (whole read window).
        checkpoint: The chunk's checkpoint, for comparison.
        changed: Settings that differ from those the chunk was tracked
            under ("ball", "events", "players", "stitch_margin_seconds").
        audio: "cached" (the sidecar's onsets), "reread" (given fresh),
            or "none".
        notes: Anything the reader should know (e.g. stale audio).
    """

    window: ChunkWindow
    hits: tuple[HitEvent, ...]
    bounces: tuple[BounceEvent, ...]
    nets: tuple[NetEvent, ...]
    ball: BallTrack
    events: EventTrack
    checkpoint: ChunkResult
    changed: tuple[str, ...] = ()
    audio: str = "cached"
    notes: tuple[str, ...] = field(default_factory=tuple)


def candidates_path(work_dir: Path, index: int) -> Path:
    """Where a chunk's candidate sidecar is (same rule as `CheckpointStore`).

    Args:
        work_dir: The run's work folder.
        index: The chunk.

    Returns:
        `<work_dir>/chunk_NNNN_candidates.npz`.
    """
    return Path(work_dir) / f"chunk_{index:04d}_candidates.npz"


@dataclass(frozen=True)
class LinkedChunk:
    """One chunk with its ball linked again - everything the event rules take.

    Linking is most of a replay's time (over a minute a chunk on a real
    recording, against seconds for the event rules), and it depends only
    on `ball` and `players` settings. Event-setting experiments link each
    chunk once (`link_chunk`) and run the rules on it as often as they
    like (`replay_linked`).

    Attributes:
        checkpoint: The chunk's checkpoint.
        settings: The settings the chunk was tracked under, as
            `settings_reprs` text (from the sidecar).
        ball: The linked ball track (whole read window).
        players: The labelled player tracks.
        calibration: The calibration the chunk used.
        audio: The onsets the event rules are given, or None.
        audio_source: "cached", "reread" or "none".
        notes: Anything the reader should know (e.g. stale audio).
    """

    checkpoint: ChunkResult
    settings: dict
    ball: BallTrack
    players: PlayerTracks
    calibration: Any
    audio: AudioOnsets | None
    audio_source: str
    notes: tuple[str, ...] = ()


def link_chunk(
    work_dir: Path,
    index: int,
    config: TrackerConfig | None = None,
    *,
    audio: AudioOnsets | None | str = "cached",
) -> LinkedChunk:
    """Re-links one tracked chunk's saved ball candidates.

    Args:
        work_dir: The run's work folder (checkpoints, manifest, sidecars).
        index: The chunk.
        config: Supplies `ball` and `players` (and the audio settings the
            cached onsets are checked against); the current defaults when
            omitted.
        audio: "cached" to use the sidecar's onsets; otherwise the onsets
            to use instead (None for none).

    Returns:
        The linked chunk.

    Raises:
        SidecarError: When the sidecar or checkpoint is missing or
            unreadable.
        SidecarMismatchError: When the sidecar is not this run's.
    """
    from .pipeline import CheckpointStore  # the pipeline imports this module

    config = config or TrackerConfig()
    store = CheckpointStore(Path(work_dir))
    checkpoint = store.load_chunk(index)
    if checkpoint is None:
        raise SidecarError(f"Chunk {index} has no readable checkpoint in {work_dir}.")
    sidecar = load_sidecar(store.candidates_path(index))
    check_sidecar(sidecar, checkpoint, store.read_manifest())
    calibration = checkpoint.calibration or store.load_calibration()
    if calibration is None:
        raise SidecarError(f"No calibration for chunk {index} in {work_dir}.")
    notes = []
    if isinstance(audio, str):
        heard, how = sidecar.audio, ("none" if sidecar.audio is None else "cached")
        if heard is not None and sidecar.meta.get("audio_settings") != audio_settings(config):
            notes.append(
                "The audio onsets are the ones found at tracking time, under other audio "
                "settings than now; pass fresh onsets (--reread-audio VIDEO) to use the new ones."
            )
    else:
        heard, how = audio, ("none" if audio is None else "reread")
    local = sidecar.players.label(config)
    ball = link_candidates(
        sidecar.frames,
        calibration.image_size,
        calibration,
        local,
        config.ball,
        source=sidecar.meta.get("ball_source", "unknown"),
        scene=checkpoint.scene,
    )
    return LinkedChunk(
        checkpoint=checkpoint,
        settings=dict(sidecar.meta.get("settings", {})),
        ball=ball,
        players=local,
        calibration=calibration,
        audio=heard,
        audio_source=how,
        notes=tuple(notes),
    )


def replay_linked(
    linked: LinkedChunk,
    config: TrackerConfig | None = None,
    *,
    event_detector: Callable[..., EventTrack] | None = None,
) -> ReplayResult:
    """Runs the event rules on an already linked chunk.

    The ball was linked under the settings `link_chunk` was given; only
    `config.events` and the stitch margin are read here, and `changed`
    compares the whole of `config` with the settings the chunk was
    tracked under - pass the one the chunk was linked with, varying only
    its events.

    Args:
        linked: From `link_chunk`.
        config: The settings; the current defaults when omitted.
        event_detector: Stands in for `events.detect_events` (tests).

    Returns:
        The replay's events and the checkpoint to compare them with.
    """
    config = config or TrackerConfig()
    now = settings_reprs(config)
    changed = tuple(name for name in now if linked.settings.get(name) != now[name])
    detector = event_detector or events_stage.detect_events
    found = detector(linked.ball, linked.players, linked.calibration, linked.audio, config.events)
    checkpoint = linked.checkpoint
    window = checkpoint.window
    margin = config.pipeline.stitch_margin_seconds
    return ReplayResult(
        window=window,
        hits=tuple(h for h in found.hits if window.keeps(h.pts, margin)),
        bounces=tuple(b for b in found.bounces if window.keeps(b.pts, margin)),
        nets=tuple(n for n in found.nets if window.keeps(n.pts, margin)),
        ball=found.ball,
        events=found,
        checkpoint=checkpoint,
        changed=changed,
        audio=linked.audio_source,
        notes=linked.notes,
    )


def replay_chunk(
    work_dir: Path,
    index: int,
    config: TrackerConfig | None = None,
    *,
    event_detector: Callable[..., EventTrack] | None = None,
    audio: AudioOnsets | None | str = "cached",
) -> ReplayResult:
    """Re-runs linking and event detection on one tracked chunk.

    Args:
        work_dir: The run's work folder (checkpoints, manifest, sidecars).
        index: The chunk.
        config: The settings to replay with; the current defaults when
            omitted.
        event_detector: Stands in for `events.detect_events` (tests).
        audio: "cached" to use the sidecar's onsets; otherwise the onsets
            to use instead (None for none).

    Returns:
        The replay's events and the checkpoint to compare them with.

    Raises:
        SidecarError: When the sidecar or checkpoint is missing or
            unreadable.
        SidecarMismatchError: When the sidecar is not this run's.
    """
    config = config or TrackerConfig()
    linked = link_chunk(work_dir, index, config, audio=audio)
    return replay_linked(linked, config, event_detector=event_detector)


def replayed_checkpoint(result: ReplayResult) -> ChunkResult:
    """The chunk's checkpoint with the replay's events in place of its own.

    Everything the event stage decides is replaced - hits, bounces, nets,
    the ball track the events read (as the chunk keeps it) and the
    discarded kinks; everything decided before it (players, calibration,
    drift, timing) and the poses are kept. Poses were estimated only
    around the hits tracking found, so a hit the replay adds has none and
    its stroke is named without a pose when the match is staged.

    For experiments: write it into a *copy* of the work folder and re-stage
    from that copy, never over the run's own checkpoints.

    Args:
        result: From `replay_chunk` or `replay_linked`.

    Returns:
        The replaced checkpoint.
    """
    checkpoint, found = result.checkpoint, result.events
    window = checkpoint.window
    discards = tuple(d for d in found.discards if window.owns(d.pts))
    return replace(
        checkpoint,
        hits=result.hits,
        bounces=result.bounces,
        nets=result.nets,
        ball=CompactBallTrack.from_track(
            found.ball, keep=window.owns, segment_offset=window.index * SEGMENT_STRIDE
        ),
        discarded_kinks=(
            len(discards)
            if found.discards and len(found.discards) == found.discarded_kinks
            else found.discarded_kinks
        ),
        discards=discards,
    )


@dataclass(frozen=True)
class KindComparison:
    """How one kind of event in a replay compares with the checkpoint.

    Attributes:
        kind: "hits", "bounces" or "nets".
        checkpoint: How many the checkpoint has.
        replay: How many the replay found.
        same: Present in both, identical in every field.
        changed: Present in both at the same time (and side), some field
            different.
        only_checkpoint: Times found only by the checkpoint.
        only_replay: Times found only by the replay.
    """

    kind: str
    checkpoint: int
    replay: int
    same: int
    changed: tuple[float, ...]
    only_checkpoint: tuple[float, ...]
    only_replay: tuple[float, ...]

    @property
    def identical(self) -> bool:
        """Whether the replay matches the checkpoint exactly."""
        return not (self.changed or self.only_checkpoint or self.only_replay) and (
            self.checkpoint == self.replay == self.same
        )


def _key(event: Any) -> tuple:
    """Pairs an event across runs by its time (to the microsecond) and side."""
    side = getattr(event, "side", None) or getattr(event, "half", None)
    return round(float(event.pts), 6), side


def _compare_kind(kind: str, before: Sequence[Any], after: Sequence[Any]) -> KindComparison:
    """Compares one kind of event (internal)."""
    old = {_key(e): e for e in before}
    new = {_key(e): e for e in after}
    both = sorted(set(old) & set(new), key=lambda k: k[0])
    same = sum(1 for k in both if old[k].to_dict() == new[k].to_dict())
    return KindComparison(
        kind=kind,
        checkpoint=len(before),
        replay=len(after),
        same=same,
        changed=tuple(k[0] for k in both if old[k].to_dict() != new[k].to_dict()),
        only_checkpoint=tuple(sorted(k[0] for k in set(old) - set(new))),
        only_replay=tuple(sorted(k[0] for k in set(new) - set(old))),
    )


def compare(result: ReplayResult) -> tuple[KindComparison, ...]:
    """Compares a replay's hits, bounces and nets with its checkpoint's.

    Args:
        result: From `replay_chunk`.

    Returns:
        One comparison per kind.
    """
    checkpoint = result.checkpoint
    return (
        _compare_kind("hits", checkpoint.hits, result.hits),
        _compare_kind("bounces", checkpoint.bounces, result.bounces),
        _compare_kind("nets", checkpoint.nets, result.nets),
    )


def describe(result: ReplayResult, comparisons: Sequence[KindComparison]) -> list[str]:
    """Printable lines for one chunk's replay.

    Args:
        result: The replay.
        comparisons: `compare(result)`.

    Returns:
        A header line, one line per kind, and any notes.
    """
    window = result.window
    changed = ", ".join(result.changed) if result.changed else "none"
    lines = [
        f"Chunk {window.index} ({window.start:.0f}-{window.end:.0f}s): settings changed since "
        f"tracking: {changed}; audio {result.audio}."
    ]
    for item in comparisons:
        verdict = "identical" if item.identical else "differs"
        line = (
            f"  {item.kind}: checkpoint {item.checkpoint}, replay {item.replay} "
            f"({item.same} identical) - {verdict}"
        )
        if item.changed:
            line += f"; changed at {_times(item.changed)}"
        if item.only_checkpoint:
            line += f"; only in checkpoint at {_times(item.only_checkpoint)}"
        if item.only_replay:
            line += f"; only in replay at {_times(item.only_replay)}"
        lines.append(line)
    lines += [f"  NOTE: {note}" for note in result.notes]
    return lines


def _times(values: Sequence[float], most: int = 8) -> str:
    """A short list of times for a printed line (internal)."""
    shown = ", ".join(f"{v:.2f}s" for v in values[:most])
    return shown + (f" (+{len(values) - most} more)" if len(values) > most else "")


def sidecar_indexes(work_dir: Path) -> list[int]:
    """The chunks that have a candidate sidecar in a work folder.

    Args:
        work_dir: The folder.

    Returns:
        Their indexes, ascending.
    """
    found = []
    for path in Path(work_dir).glob("chunk_*_candidates.npz"):
        try:
            found.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(found)
