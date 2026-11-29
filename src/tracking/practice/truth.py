"""Ground truth for a practice session, and how the tracker did against it.

A scripted wall session is the one place the tracker can be checked
against an answer the player knows: in a "forehands" block of 30, every
hit is a forehand and there were 30 of them. The player writes that down
in a small truth file (`docs/practice-sessions.md` has a template):

.. code-block:: json

    {
      "video": "wall_2026-12-01.mp4",
      "blocks": [
        {"label": "forehands", "stroke": "forehand", "start": "0:42", "hits": 30, "misses": 2},
        {"label": "backhands", "stroke": "backhand", "start": "3:55", "end": "7:10",
         "hits": 30, "misses": 4},
        {"label": "volleys", "stroke": "volley", "start": "7:40", "hits": 20},
        {"label": "free", "stroke": "mixed", "start": "9:05", "end": "11:30"}
      ]
    }

* `start` is required: seconds (`42.5`) or `m:ss` / `h:mm:ss`, read off the
  video player where the block's first hit is about to happen. **Spoken
  cues are not detected from the audio** - doing that robustly would need
  speech recognition this project does not carry - so block times are
  asked for.
* `end` is optional: the next block's start, or the end of the video.
* `stroke` is one of forehand, backhand, forehand_volley, backhand_volley,
  volley (either side), overhead, or mixed (no stroke truth).
* `hits` is how many times the racket struck the ball in the block, misses
  included; `misses` how many of those did not come back. Either may be
  left out, and then nothing is scored against it.
* `hit_times` (optional) lists the hits' own times, if the player marked
  them from the video; hit timing is then scored hit by hit.

What is scored, per block
-------------------------
* **Hit count** - with only a count, precision and recall are *count
  bounds*: matched = min(detected, true), recall = matched / true,
  precision = matched / detected. A missed hit and a phantom one cancel
  out in a count, so these are upper bounds, and the report says so. With
  `hit_times`, hits are matched one to one within `match_tolerance` and
  precision and recall are exact.
* **Strokes** - every hit in a one-stroke block has that stroke as its
  truth. Reported as: named correctly / named (accuracy when the tracker
  spoke), unknown share (how often it abstained), and side accuracy
  (forehand vs backhand, which is told more often than the full stroke).
* **Timing** - the spread of the time between consecutive detected hits in
  the block (a scripted block is hit at a steady rhythm, so a wide spread
  points at missed or phantom hits), and, with `hit_times`, the median
  timing error of matched hits.
* **Rally breaks** - rallies detected in the block against `misses` + 1,
  informational only: a miss is not the only way a rally restarts.

**Nothing is inferred into the truth.** A block with no `hits` gets no hit
score; a "mixed" block no stroke score. The report lists what was not
scored, and why.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..strokes import BACKHAND, BACKHAND_VOLLEY, FOREHAND, FOREHAND_VOLLEY, OVERHEAD, UNKNOWN

MIXED = "mixed"
VOLLEY = "volley"

# Truth stroke -> (strokes that count as correct, the side it implies).
_TRUTH = {
    "forehand": ({FOREHAND}, "forehand"),
    "backhand": ({BACKHAND}, "backhand"),
    "forehand_volley": ({FOREHAND_VOLLEY}, "forehand"),
    "backhand_volley": ({BACKHAND_VOLLEY}, "backhand"),
    VOLLEY: ({FOREHAND_VOLLEY, BACKHAND_VOLLEY}, None),
    "overhead": ({OVERHEAD}, None),
    MIXED: (set(), None),
}

_CLOCK = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")


class TruthError(ValueError):
    """A truth file could not be read; the message says what to fix."""


def parse_time(value: object, where: str) -> float:
    """Reads a time written as seconds or as m:ss / h:mm:ss.

    Args:
        value: The written time.
        where: Which field it is, for the error message.

    Returns:
        Seconds.

    Raises:
        TruthError: If it is not a time.
    """
    if isinstance(value, bool):
        raise TruthError(f"{where}: expected a time, got {value!r}.")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip()
        found = _CLOCK.match(text)
        if found:
            hours, minutes, rest = found.groups()
            seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(rest)
        else:
            try:
                seconds = float(text)
            except ValueError:
                raise TruthError(
                    f"{where}: {value!r} is not a time; write seconds (42.5) or m:ss (0:42)."
                ) from None
    if seconds < 0:
        raise TruthError(f"{where}: a time cannot be negative.")
    return seconds


def _count(value: object, where: str) -> int | None:
    """Reads an optional non-negative whole number."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TruthError(f"{where}: expected a whole number of at least 0, got {value!r}.")
    return value


@dataclass(frozen=True)
class TruthBlock:
    """One scripted block, as the player noted it.

    Attributes:
        label: The block's name ("forehands").
        stroke: The stroke every hit in it was (see the module docstring),
            or "mixed".
        start: Where the block starts, seconds on the video's clock.
        end: Where it ends; None until resolved (`TruthFile.resolved`).
        hits: True number of hits, or None when not counted.
        misses: How many did not come back, or None.
        hit_times: The hits' own times, if marked; empty otherwise.
        notes: Anything else the player wrote.
    """

    label: str
    stroke: str
    start: float
    end: float | None
    hits: int | None
    misses: int | None
    hit_times: tuple[float, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class TruthFile:
    """A session's truth.

    Attributes:
        blocks: The blocks, in time order.
        video: The video's name, as written (informational).
        handedness: The player's hand, if written.
    """

    blocks: tuple[TruthBlock, ...]
    video: str | None = None
    handedness: str | None = None

    def resolved(self, video_end: float) -> tuple[TruthBlock, ...]:
        """The blocks with every end filled in.

        Args:
            video_end: The end of the video (or of the tracked range).

        Returns:
            Each block, ending where written, else where the next starts,
            else at `video_end`.
        """
        out = []
        for number, block in enumerate(self.blocks):
            end = block.end
            if end is None:
                end = self.blocks[number + 1].start if number + 1 < len(self.blocks) else video_end
            out.append(
                TruthBlock(
                    block.label, block.stroke, block.start, end, block.hits, block.misses,
                    block.hit_times, block.notes,
                )
            )
        return tuple(out)


def read_truth(data: Mapping) -> TruthFile:
    """Reads a truth file's contents.

    Args:
        data: The parsed JSON object.

    Returns:
        The truth, blocks sorted by start.

    Raises:
        TruthError: If anything is missing or malformed, saying what.
    """
    raw = data.get("blocks")
    if not isinstance(raw, list) or not raw:
        raise TruthError('A truth file needs a non-empty "blocks" list.')
    blocks = []
    for number, item in enumerate(raw, start=1):
        where = f"block {number}"
        if not isinstance(item, Mapping):
            raise TruthError(f"{where}: expected an object.")
        stroke = str(item.get("stroke", "")).strip().lower().replace(" ", "_").replace("-", "_")
        if stroke not in _TRUTH:
            raise TruthError(
                f"{where}: stroke {item.get('stroke')!r} is not one of {', '.join(_TRUTH)}."
            )
        if "start" not in item:
            raise TruthError(
                f"{where}: needs a start time. Spoken cues are not detected from the audio; "
                "read the block's start off the video player."
            )
        start = parse_time(item["start"], f"{where} start")
        end = None if item.get("end") is None else parse_time(item["end"], f"{where} end")
        if end is not None and end <= start:
            raise TruthError(f"{where}: end ({end:.1f}s) must come after start ({start:.1f}s).")
        times = item.get("hit_times") or []
        if not isinstance(times, list):
            raise TruthError(f"{where}: hit_times must be a list of times.")
        hit_times = tuple(sorted(parse_time(t, f"{where} hit_times") for t in times))
        hits = _count(item.get("hits"), f"{where} hits")
        if hit_times and hits is not None and hits != len(hit_times):
            raise TruthError(
                f"{where}: hits says {hits} but {len(hit_times)} hit_times are listed."
            )
        misses = _count(item.get("misses"), f"{where} misses")
        if hits is not None and misses is not None and misses > hits:
            raise TruthError(f"{where}: more misses ({misses}) than hits ({hits}).")
        blocks.append(
            TruthBlock(
                label=str(item.get("label") or f"block {number}"),
                stroke=stroke,
                start=start,
                end=end,
                hits=hits if hits is not None or not hit_times else len(hit_times),
                misses=misses,
                hit_times=hit_times,
                notes=str(item.get("notes", "")),
            )
        )
    blocks.sort(key=lambda b: b.start)
    for one, two in zip(blocks, blocks[1:]):
        if one.end is not None and one.end > two.start:
            raise TruthError(f"Blocks {one.label!r} and {two.label!r} overlap.")
    hand = data.get("handedness")
    if hand is not None and hand not in ("right", "left"):
        raise TruthError(f"handedness must be 'right' or 'left', got {hand!r}.")
    return TruthFile(tuple(blocks), data.get("video"), hand)


def load_truth(path: Path | str) -> TruthFile:
    """Reads a truth file.

    Args:
        path: The JSON file.

    Returns:
        The truth.

    Raises:
        TruthError: If it is not valid JSON or not a valid truth file.
        OSError: If it cannot be read.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise TruthError(f"{Path(path).name}: not valid JSON ({error}).") from error
    if not isinstance(data, dict):
        raise TruthError(f"{Path(path).name}: expected a JSON object with a blocks list.")
    return read_truth(data)


def _ratio(top: float, bottom: float) -> float | None:
    """top / bottom rounded, or None when there is no bottom."""
    return round(top / bottom, 3) if bottom else None


def match_times(
    detected: Sequence[float], truth: Sequence[float], tolerance: float
) -> list[tuple[float, float]]:
    """Pairs detected hits with true ones, one to one, nearest first.

    Args:
        detected: Detected hit times.
        truth: True hit times.
        tolerance: Largest time difference a pair may have.

    Returns:
        (detected, true) pairs.
    """
    candidates = sorted(
        (abs(d - t), i, j)
        for i, d in enumerate(detected)
        for j, t in enumerate(truth)
        if abs(d - t) <= tolerance
    )
    used_d, used_t, pairs = set(), set(), []
    for _, i, j in candidates:
        if i in used_d or j in used_t:
            continue
        used_d.add(i)
        used_t.add(j)
        pairs.append((detected[i], truth[j]))
    return sorted(pairs)


def _strokes(block: TruthBlock, hits: Sequence[dict]) -> dict | None:
    """Stroke scores for a one-stroke block, or None for a mixed one."""
    correct_names, side = _TRUTH[block.stroke]
    if block.stroke == MIXED:
        return None
    names = [((h.get("stroke") or {}).get("stroke") or {}).get("value", UNKNOWN) for h in hits]
    sides = [
        (((h.get("stroke") or {}).get("side")) or {}).get("value") for h in hits
    ]
    named = [n for n in names if n != UNKNOWN]
    right = sum(n in correct_names for n in named)
    told = [s for s in sides if s is not None]
    out = {
        "truth": block.stroke,
        "detected_hits": len(hits),
        "named": len(named),
        "named_correctly": right,
        "accuracy_when_named": _ratio(right, len(named)),
        "accuracy_of_all_hits": _ratio(right, len(hits)),
        "unknown_share": _ratio(len(hits) - len(named), len(hits)),
        "named_as": {n: names.count(n) for n in sorted(set(names))},
        "side_truth": side,
    }
    if side is not None:
        out["side_told"] = len(told)
        out["side_correct"] = sum(s == side for s in told)
        out["side_accuracy"] = _ratio(out["side_correct"], len(told))
    return out


def _spread(values: Sequence[float]) -> dict | None:
    """Median, quartile range and variation of some intervals."""
    if not values:
        return None
    data = np.asarray(values, dtype=float)
    low, high = np.percentile(data, [25, 75])
    mean = float(data.mean())
    return {
        "n": len(data),
        "median": round(float(np.median(data)), 3),
        "iqr": round(float(high - low), 3),
        "cv": round(float(data.std() / mean), 3) if mean > 0 else None,
    }


@dataclass(frozen=True)
class EvaluationConfig:
    """Settings for scoring a session against its truth.

    Attributes:
        match_tolerance: With `hit_times`, the largest difference between a
            detected and a true hit's time that still pairs them.
        measured_only: Score only hits seen in the picture (not those
            inferred) - for checking the detector on its own.
    """

    match_tolerance: float = 0.25
    measured_only: bool = False


@dataclass
class BlockReport:
    """How the tracker did in one block.

    Attributes:
        label: The block's name.
        start: Its start, seconds.
        end: Its end, seconds.
        hits: Hit-count (or hit-by-hit) scores, or None when not counted.
        strokes: Stroke scores, or None for a mixed block.
        timing: Tempo spread and, with hit_times, timing error.
        rallies: Rallies detected in the block, and misses + 1 when noted.
        not_scored: What was not scored, and why.
    """

    label: str
    start: float
    end: float
    hits: dict | None
    strokes: dict | None
    timing: dict
    rallies: dict
    not_scored: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return dict(self.__dict__)


def evaluate(
    session: Mapping, truth: TruthFile, config: EvaluationConfig | None = None
) -> dict:
    """Scores a staged practice session against the player's truth.

    Args:
        session: The staged session (`session.load_session`).
        truth: The truth.
        config: Tolerance and which hits count.

    Returns:
        Per-block reports, totals across blocks, and what the scores mean.
    """
    config = config or EvaluationConfig()
    video_range = session.get("video", {}).get("range") or [0.0, float("inf")]
    blocks = truth.resolved(float(video_range[1]))
    all_hits = [
        h for h in session.get("hits", []) if not config.measured_only or h["provenance"] != (
            "inferred"
        )
    ]
    rallies = session.get("rallies", [])
    reports = []
    totals = {"true": 0, "detected": 0, "matched": 0, "named": 0, "correct": 0, "hits": 0}
    for block in blocks:
        inside = [h for h in all_hits if block.start <= h["pts"] <= block.end]
        detected = [h["pts"] for h in inside]
        not_scored = []
        partly = video_range[0] > block.start or video_range[1] < block.end
        if partly:
            not_scored.append(
                f"the block runs {block.start:.1f}-{block.end:.1f}s but only "
                f"{video_range[0]:.1f}-{video_range[1]:.1f}s was tracked"
            )
        hits = None
        timing = {"tempo_seconds": _spread([b - a for a, b in zip(detected, detected[1:])])}
        if block.hit_times:
            pairs = match_times(detected, block.hit_times, config.match_tolerance)
            errors = [abs(d - t) for d, t in pairs]
            hits = {
                "method": f"hit by hit, within {config.match_tolerance:.2f}s",
                "true": len(block.hit_times),
                "detected": len(detected),
                "matched": len(pairs),
                "recall": _ratio(len(pairs), len(block.hit_times)),
                "precision": _ratio(len(pairs), len(detected)),
            }
            timing["median_error_seconds"] = (
                round(float(np.median(errors)), 4) if errors else None
            )
            timing["true_tempo_seconds"] = _spread(
                [b - a for a, b in zip(block.hit_times, block.hit_times[1:])]
            )
        elif block.hits is not None:
            matched = min(len(detected), block.hits)
            hits = {
                "method": "count only: upper bounds (a missed hit and a phantom cancel out)",
                "true": block.hits,
                "detected": len(detected),
                "matched": matched,
                "recall": _ratio(matched, block.hits),
                "precision": _ratio(matched, len(detected)),
                "count_error": len(detected) - block.hits,
            }
        else:
            not_scored.append("hits: no true count was written for this block")
        if hits is not None and not partly:
            totals["true"] += hits["true"]
            totals["detected"] += hits["detected"]
            totals["matched"] += hits["matched"]
        strokes = _strokes(block, inside)
        if strokes is None:
            not_scored.append("strokes: a mixed block has no stroke truth")
        elif not partly:
            totals["named"] += strokes["named"]
            totals["correct"] += strokes["named_correctly"]
            totals["hits"] += strokes["detected_hits"]
        in_block = [r for r in rallies if block.start <= r["start"] <= block.end]
        rally = {"detected": len(in_block)}
        if block.misses is not None:
            rally["misses_plus_one"] = block.misses + 1
        reports.append(
            BlockReport(
                block.label, block.start, block.end, hits, strokes, timing, rally, not_scored
            ).to_dict()
        )
    return {
        "kind": "practice_validation",
        "video": session.get("video", {}).get("name"),
        "truth_video": truth.video,
        "settings": {
            "match_tolerance": config.match_tolerance,
            "measured_only": config.measured_only,
        },
        "blocks": reports,
        "totals": {
            "true_hits": totals["true"],
            "detected_hits": totals["detected"],
            "matched_hits": totals["matched"],
            "recall": _ratio(totals["matched"], totals["true"]),
            "precision": _ratio(totals["matched"], totals["detected"]),
            "stroke_accuracy_when_named": _ratio(totals["correct"], totals["named"]),
            "stroke_unknown_share": _ratio(totals["hits"] - totals["named"], totals["hits"]),
        },
        "meaning": [
            "Totals cover only blocks inside the tracked range.",
            "Count-only recall and precision are upper bounds; mark hit_times for exact ones.",
            "Stroke accuracy is over the hits the tracker named; unknown share is how often it "
            "abstained. Both are needed: a tracker that names little can look accurate.",
            "This scores the tracker on this session only - one player, one wall, one light.",
        ],
    }


def format_report(report: Mapping) -> str:
    """The evaluation as lines a person reads.

    Args:
        report: `evaluate`'s result.

    Returns:
        The text.
    """

    def pct(value: float | None) -> str:
        """A ratio as a percentage, or a dash."""
        return "-" if value is None else f"{value:.0%}"

    lines = [f"Practice validation: {report.get('video')}"]
    for block in report["blocks"]:
        lines.append(f"\n[{block['label']}] {block['start']:.1f}-{block['end']:.1f}s")
        hits = block["hits"]
        if hits is not None:
            lines.append(
                f"  hits: {hits['detected']} detected vs {hits['true']} true - recall "
                f"{pct(hits['recall'])}, precision {pct(hits['precision'])} ({hits['method']})"
            )
        strokes = block["strokes"]
        if strokes is not None:
            line = (
                f"  strokes ({strokes['truth']}): {strokes['named_correctly']}/{strokes['named']}"
                f" named correctly ({pct(strokes['accuracy_when_named'])}), unknown "
                f"{pct(strokes['unknown_share'])}"
            )
            if strokes.get("side_truth"):
                line += f"; side right {strokes['side_correct']}/{strokes['side_told']}"
            lines.append(line)
        tempo = block["timing"].get("tempo_seconds")
        if tempo:
            lines.append(
                f"  tempo: median {tempo['median']:.2f}s between hits, IQR {tempo['iqr']:.2f}s"
            )
        if block["timing"].get("median_error_seconds") is not None:
            lines.append(f"  timing error: median {block['timing']['median_error_seconds']:.3f}s")
        rally = block["rallies"]
        if "misses_plus_one" in rally:
            lines.append(
                f"  rallies: {rally['detected']} detected; misses + 1 = {rally['misses_plus_one']}"
            )
        for reason in block["not_scored"]:
            lines.append(f"  not scored: {reason}")
    totals = report["totals"]
    lines.append(
        f"\nTotal: recall {pct(totals['recall'])}, precision {pct(totals['precision'])}, "
        f"stroke accuracy when named {pct(totals['stroke_accuracy_when_named'])}, unknown "
        f"{pct(totals['stroke_unknown_share'])}"
    )
    lines.extend(f"* {line}" for line in report["meaning"])
    return "\n".join(lines)
