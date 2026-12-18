"""The staged practice session: what was tracked, the stats, and what was not.

A practice session is **staged JSON only** - never SQL, and with no review
gate, because nothing in it is scored: there is no point, game or winner
to get wrong. It still keeps the tracker's rules: every hit carries its
provenance and confidence, abstentions stay abstentions (an unknown
stroke is counted as unknown, never folded into a guess), and
`not_measured` says in sentences what this session could not measure and
why.

The file goes to a per-user folder outside the repository by default
(`default_output_dir`), next to the model weights, since it is personal
footage-derived data.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .. import models
from ..ball import BallTrack
from ..provenance import Provenance, provenance_counts
from .events import PracticeEvent, SessionEvents
from .player import PlayerSighting, PlayerTrack
from .strokes import PracticeStroke, stroke_counts

KIND = "practice_session"
FORMAT = 1


def default_output_dir() -> Path:
    """The per-user folder staged practice sessions go to, outside any repository.

    Returns:
        `<the model weights folder's parent>/practice`, e.g.
        `%LOCALAPPDATA%/rally-ai/practice` on Windows. Not created here.
    """
    return models.default_weights_dir().parent / "practice"


def _spread(values: Sequence[float]) -> dict | None:
    """Count, median, mean, quartile range and variation of some durations."""
    if not values:
        return None
    data = np.asarray(values, dtype=float)
    mean = float(data.mean())
    low, high = np.percentile(data, [25, 75])
    return {
        "n": int(len(data)),
        "median": round(float(np.median(data)), 3),
        "mean": round(mean, 3),
        "iqr": round(float(high - low), 3),
        "cv": round(float(data.std() / mean), 3) if mean > 0 else None,
    }


def tempo_intervals(events: SessionEvents) -> list[float]:
    """Seconds between consecutive hits of the same rally.

    Args:
        events: The session's events.

    Returns:
        Every such interval, in order.
    """
    out = []
    for rally in events.rallies:
        times = [events.hits[i].pts for i in rally.hits]
        out.extend(float(b - a) for a, b in zip(times, times[1:]))
    return out


def hit_to_wall(events: SessionEvents, within: float) -> list[float]:
    """Seconds from each hit to the next wall rebound, before the next hit.

    Args:
        events: The session's events.
        within: Longest such time counted.

    Returns:
        One duration per hit whose rebound was seen.
    """
    walls = [w.pts for w in events.walls]
    hits = [h.pts for h in events.hits]
    out = []
    for number, pts in enumerate(hits):
        stop = hits[number + 1] if number + 1 < len(hits) else pts + within
        later = [w for w in walls if pts < w < min(stop, pts + within)]
        if later:
            out.append(round(later[0] - pts, 4))
    return out


def session_stats(
    events: SessionEvents,
    strokes: Mapping[int, PracticeStroke],
    positions: Mapping[int, tuple[float, float]],
    max_hit_gap: float,
) -> dict:
    """The consistency numbers for a session.

    Args:
        events: The session's events.
        strokes: Hit index to its stroke.
        positions: Hit index to the player's feet in metres (only when the
            floor was calibrated).
        max_hit_gap: Longest hit-to-rebound time counted.

    Returns:
        Hits (by provenance), rallies and their lengths, stroke and side
        counts, tempo, hit-to-wall time, and - with positions - where the
        player stood and how much that varied.
    """
    lengths = [len(rally.hits) for rally in events.rallies]
    stats = {
        "hits": len(events.hits),
        "hits_by_provenance": provenance_counts(h.provenance for h in events.hits),
        "hits_confirmed_by_sound": sum("audio" in h.cues for h in events.hits),
        "wall_rebounds": len(events.walls),
        "ground_bounces": len(events.bounces),
        "rallies": len(events.rallies),
        "hits_per_rally": {
            "mean": round(float(np.mean(lengths)), 2) if lengths else None,
            "median": float(np.median(lengths)) if lengths else None,
            "longest": max(lengths) if lengths else 0,
            "lengths": lengths,
        },
        "tempo_seconds": _spread(tempo_intervals(events)),
        "hit_to_wall_seconds": _spread(hit_to_wall(events, max_hit_gap)),
    }
    stats.update(stroke_counts(strokes))
    if positions:
        spots = np.array(list(positions.values()), dtype=float)
        stats["position_m"] = {
            "n": int(len(spots)),
            "median": [round(float(v), 2) for v in np.median(spots, axis=0)],
            "std": [round(float(v), 2) for v in spots.std(axis=0)],
        }
    return stats


def not_measured(calibrated: bool, audio: bool, pose: bool) -> list[str]:
    """What this session could not measure, one sentence each.

    Args:
        calibrated: Whether the floor was calibrated.
        audio: Whether the recording's sound could be read.
        pose: Whether a pose model ran.

    Returns:
        The sentences.
    """
    lines = [
        "Ball speed: not measured. The ball is in the air between the racket and the wall, "
        "and the wall's distance is not part of any calibration, so no speed is given.",
        "Spin: not attempted (not visible at this resolution).",
        "Where the ball struck the wall, and whether a shot was a good one: not measured.",
        "Misses: a rally ends when the ball is lost; whether that was a miss, a mishit or the "
        "ball being caught is not told.",
    ]
    if not calibrated:
        lines.append(
            "No floor calibration: no positions in metres, no distances, no speeds. Hits, "
            "rallies, strokes and timing are from the picture and the sound only. Floor marks "
            "(docs/practice-sessions.md) would add where you stood."
        )
    if not audio:
        lines.append("No sound could be read: every hit is timed from the picture alone.")
    if not pose:
        lines.append(
            "No pose model ran: strokes were named from the ball's position against your body "
            "alone, so more are unknown."
        )
    return lines


def _hit_entry(
    index: int,
    hit: PracticeEvent,
    rally: int | None,
    stroke: PracticeStroke | None,
    bounce: str,
    position: dict | None,
) -> dict:
    """One hit as staged."""
    entry = hit.to_dict()
    entry.pop("kind")
    entry.update(
        {
            "index": index,
            "rally": rally,
            "stroke": None if stroke is None else stroke.to_dict(),
            "bounce": bounce,
            "position_m": position,
        }
    )
    return entry


def tracks_dict(player: PlayerTrack, ball: BallTrack, size: Sequence[int]) -> dict:
    """The per-frame tracks an overlay needs: the player's box and the ball.

    Only what was tracked is kept - player detections (every n-th frame;
    the box between two is interpolated on reading, never stored) and the
    ball's known positions, each marked seen or bridged. Nothing here is a
    speed or a world position: all of it is processed-frame pixels.

    Args:
        player: The player's track.
        ball: The ball's track.
        size: The processed frame's (width, height).

    Returns:
        A JSON-ready block; read back with `player_from_tracks`.
    """
    sightings = player.sightings
    observations = ball.observations
    return {
        "frame_size": [int(size[0]), int(size[1])],
        "clock": "the video's own presentation timestamps, seconds",
        "player": {
            "source": player.source,
            "max_interpolation_seconds": player.max_interpolation_seconds,
            "pts": [round(s.pts, 4) for s in sightings],
            "box": [[round(float(v), 1) for v in s.box] for s in sightings],
            "confidence": [round(s.confidence, 3) for s in sightings],
        },
        "ball": {
            "source": ball.source,
            "pts": [round(o.pts, 4) for o in observations],
            "xy": [[round(float(v), 1) for v in o.image_xy] for o in observations],
            "measured": [o.provenance is Provenance.MEASURED for o in observations],
        },
    }


def player_from_tracks(tracks: Mapping) -> PlayerTrack:
    """Reads the player's track back from a session's `tracks` block.

    Args:
        tracks: `session["tracks"]`, as `tracks_dict` wrote it.

    Returns:
        The track, interpolating between detections exactly as the run did.
    """
    block = tracks["player"]
    sightings = tuple(
        PlayerSighting(float(pts), tuple(float(v) for v in box), float(sure), Provenance.MEASURED)
        for pts, box, sure in zip(block["pts"], block["box"], block["confidence"])
    )
    return PlayerTrack(
        sightings=sightings,
        detector_times=tuple(s.pts for s in sightings),
        ignored=0,
        source=str(block.get("source", "")),
        max_interpolation_seconds=float(block["max_interpolation_seconds"]),
    )


def build_session(
    *,
    video: dict,
    events: SessionEvents,
    strokes: Mapping[int, PracticeStroke],
    bounce_status: Mapping[int, str],
    positions: Mapping[int, dict],
    ground: dict,
    ball_quality: dict,
    player_quality: dict,
    audio: dict,
    models_used: dict,
    notes: Sequence[str],
    max_hit_gap: float,
    unclassified_kept: int,
    bounce_positions: Mapping[int, dict] | None = None,
    tracks: dict | None = None,
) -> dict:
    """Assembles the staged session.

    Args:
        video: The recording and the range tracked.
        events: The session's events.
        strokes: Hit index to its stroke.
        bounce_status: Hit index to "seen", "not seen (followed)" or
            "unknown".
        positions: Hit index to the player's feet as a tagged dict.
        ground: `GroundResult.to_dict()`.
        ball_quality: The ball track's quality over the range.
        player_quality: The player track's quality.
        audio: Whether sound was read, and the onset times.
        models_used: Detector and classifier names.
        notes: Sentences about this run.
        max_hit_gap: Longest hit-to-rebound time counted.
        unclassified_kept: Most unclassified turns whose reason is kept.
        bounce_positions: Bounce index to its tagged floor position.
        tracks: The per-frame player and ball tracks (`tracks_dict`), kept
            for overlays; left out of the file when None.

    Returns:
        The JSON-ready session.
    """
    rally_of = {i: rally.index for rally in events.rallies for i in rally.hits}
    hits = [
        _hit_entry(
            index,
            hit,
            rally_of.get(index),
            strokes.get(index),
            bounce_status.get(index, "unknown"),
            positions.get(index),
        )
        for index, hit in enumerate(events.hits)
    ]
    bounce_positions = bounce_positions or {}
    bounces = []
    for index, bounce in enumerate(events.bounces):
        entry = bounce.to_dict()
        entry["position_m"] = bounce_positions.get(index)
        bounces.append(entry)
    plain = {i: tuple(p["value"]) for i, p in positions.items()}
    reasons: dict[str, int] = {}
    for item in events.unclassified:
        reasons[item.reason] = reasons.get(item.reason, 0) + 1
    calibrated = ground.get("plane") is not None
    session = {
        "kind": KIND,
        "format": FORMAT,
        "source": "practice-pipeline-v1",
        "video": video,
        "calibration": ground,
        "models": models_used,
        "player": player_quality,
        "ball": ball_quality,
        "audio": audio,
        "hits": hits,
        "walls": [w.to_dict() for w in events.walls],
        "bounces": bounces,
        "rallies": [rally.to_dict() for rally in events.rallies],
        "unclassified": {
            "count": len(events.unclassified),
            "by_reason": reasons,
            "kept": [u.to_dict() for u in events.unclassified[:unclassified_kept]],
        },
        "stats": session_stats(events, strokes, plain, max_hit_gap),
        "not_measured": not_measured(
            calibrated, bool(audio.get("read")), bool(models_used.get("pose"))
        ),
        "notes": list(notes),
        "provenance": {
            "hits": provenance_counts(h.provenance for h in events.hits),
            "strokes": provenance_counts(
                s.label.stroke.provenance for s in strokes.values()
            ),
            "positions": provenance_counts(
                Provenance.parse(p["provenance"]) for p in positions.values()
            ),
        },
    }
    if tracks is not None:
        session["tracks"] = tracks
    return session


def session_text(session: Mapping) -> str:
    """A session as JSON text: indented to read, the per-frame tracks on one line.

    The tracks are tens of thousands of numbers for an hour; one per line
    made the file several times larger and slower to parse on every status
    poll, and nobody reads them by eye.

    Args:
        session: The session.

    Returns:
        The JSON text.
    """
    readable = {key: value for key, value in session.items() if key != "tracks"}
    text = json.dumps(readable, indent=2)
    if "tracks" not in session:
        return text
    tracks = json.dumps(session["tracks"], separators=(",", ":"))
    if not readable:
        return '{\n  "tracks": ' + tracks + "\n}"
    return text[:-2] + ',\n  "tracks": ' + tracks + "\n}"


def write_session(path: Path, session: dict) -> Path:
    """Writes a staged session atomically, creating its folder.

    Args:
        path: Where.
        session: The session.

    Returns:
        The path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(session_text(session), encoding="utf-8")
    os.replace(temporary, path)
    return path


def load_session(path: Path | str) -> dict:
    """Reads a staged practice session.

    Args:
        path: The file.

    Returns:
        The session.

    Raises:
        ValueError: If the file is not a practice session.
        OSError: If it cannot be read.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{Path(path).name}: not valid JSON ({error}).") from error
    if not isinstance(data, dict) or data.get("kind") != KIND:
        raise ValueError(f"{Path(path).name}: not a staged practice session.")
    return data
