"""Event-level corrections to a tracked match, with the tracker's output kept.

The review modal used to let a person set only a point's winner and ending.
The tracker's mistakes are mostly smaller than that - a hit a few frames
off, the wrong hitter, a bounce taken for a hit, a shot it never saw - and
those are what a person can see and fix while watching a point. This
module applies such fixes to a staged tracker match **without losing what
the tracker said**:

* The tracker's own rows (`MatchRecord.tracking["shots"]`) are never
  edited. Corrections live beside them in `tracking["corrections"]`, an
  overlay keyed by shot id, and `corrected_rows` applies it. So
  `tracking.evaluate.compare_confirmed` and the benchmark scorer still
  measure the tracker, never the person.
* Every change is appended to an audit history: who, when, what it was
  before, what it became, and an optional reason. Reverting a shot is
  itself a history entry; nothing is ever removed from the history.
* A corrected point's derived fields are regenerated from the corrected
  shots by the same reconstruction that produced them
  (`reconstruct.reconstruct_all` with the tracker's rules), so a fixed
  serve or hitter flows through to `is_serving`, the serve-in fields and
  `net_approach` consistently.
* The review gate is never bypassed. A correction never clears
  `needs_review`. Who won is regenerated only when the point's ending -
  its last shot's result - was itself stated by a person; when a
  correction changes what the tracker's own (unconfirmed) ending would
  mean, the winner is cleared to unknown rather than replaced by a new
  guess (no placeholders). A point already confirmed keeps the person's
  choice, and is flagged again if the corrected shots now contradict it.

Everything here is staged-JSON only - nothing becomes a database column.
`tracking.benchmark.labels_from_corrections` turns the history into
benchmark labels, so correcting the tracker also measures it.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import reconstruct, review
from .raw import RawShotRow
from .records import MatchRecord, PointRecord

logger = logging.getLogger(__name__)

CORRECTIONS_FORMAT = 1

# The reconstruction rules the tracker stages with - the same values as
# `tracking.evaluate.TRACKER_RULES` (a test holds the two equal). Copied
# rather than imported so this package never depends on `tracking`.
TRACKER_RULES = {
    "fold_chains": True,
    "boundaries": "serve",
    "trust_serve_labels": True,
    "unknown_result_loses": True,
}

EDITABLE_FIELDS = ("video_time", "player", "stroke", "result", "shot_type")
VALID_RESULTS = ("In", "Out", "Net")
VALID_STROKES = (
    "Serve",
    "Forehand",
    "Backhand",
    "Forehand Volley",
    "Backhand Volley",
    "Overhead",
    "Unclear",
)
VALID_SHOT_TYPES = (
    "first_serve",
    "second_serve",
    "first_return",
    "second_return",
    "serve_plus_one",
    "return_plus_one",
    "in_play",
    "none",
)
# Why a tracker shot is deleted: it was no event at all ("false"), or the
# ball touching the ground, taken for a hit ("bounce") - a fix of the
# event's type, kept apart because it is a different tracker error.
DELETE_KINDS = ("false", "bounce")
OPERATIONS = ("edit", "delete", "add", "revert")

# The derived fields a correction regenerates, and what is remembered as
# the point's state before its first correction.
_DERIVED = (
    "is_serving",
    "point_won",
    "point_end_type",
    "first_serve_in",
    "second_serve_in",
    "net_approach",
)
_ROW_FIELDS = tuple(RawShotRow.__dataclass_fields__)


class CorrectionError(ValueError):
    """Raised when a correction cannot be applied; nothing is changed then."""


def shot_id(point_number: int, shot_number: int) -> str:
    """The id of one of the tracker's own shots.

    Args:
        point_number: Its point (serve attempt) number.
        shot_number: Its number within that point, as the tracker staged it.

    Returns:
        "p<point>s<shot>", e.g. "p12s3".
    """
    return f"p{int(point_number)}s{int(shot_number)}"


def _utc_now() -> str:
    """The current time, ISO 8601 in UTC to the second."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _block(tracking: dict) -> dict:
    """The corrections block, created empty when absent."""
    block = tracking.setdefault("corrections", {})
    block.setdefault("format", CORRECTIONS_FORMAT)
    block.setdefault("shots", {})
    block.setdefault("history", [])
    block.setdefault("points", {})
    return block


def _require_tracked(record: MatchRecord) -> dict:
    """The record's tracking block, or an error for a match not tracked."""
    tracking = record.tracking
    if not tracking or tracking.get("shots") is None:
        raise CorrectionError(
            "Only a match staged by the tracker has shot events to correct; this one was "
            "imported from an export."
        )
    return tracking


@dataclass(frozen=True)
class CurrentShot:
    """One shot as the reviewer now sees it.

    Attributes:
        id: Its id: "p<point>s<n>" for one of the tracker's shots,
            "p<point>a<n>" for one a person added.
        row: Its current values (RawShotRow fields), renumbered in time
            order within its point.
        status: "tracker" (untouched), "edited", "added" or, for a shot
            that is no longer in the point, "deleted".
        original: The tracker's own values, or None for an added shot.
        changed: The fields a person changed.
        delete_kind: For a deleted shot, why ("false" or "bounce").
    """

    id: str
    row: dict
    status: str
    original: dict | None
    changed: tuple[str, ...] = ()
    delete_kind: str | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {
            "id": self.id,
            "row": dict(self.row),
            "status": self.status,
            "original": None if self.original is None else dict(self.original),
            "changed": list(self.changed),
            "delete_kind": self.delete_kind,
        }


def _shots_with_ids(tracking: Mapping) -> list[CurrentShot]:
    """Every shot, tracker and added, with the overlay applied, unsorted."""
    overlay = (tracking.get("corrections") or {}).get("shots") or {}
    out = []
    for row in tracking.get("shots") or []:
        ident = shot_id(row["point_number"], row["shot_number"])
        entry = overlay.get(ident)
        if entry is None:
            out.append(CurrentShot(ident, dict(row), "tracker", dict(row)))
            continue
        if entry["op"] == "delete":
            out.append(CurrentShot(ident, dict(row), "deleted", dict(row), (), entry.get("kind")))
            continue
        values = dict(entry.get("values") or {})
        current = {**row, **values}
        changed = tuple(name for name in EDITABLE_FIELDS if current.get(name) != row.get(name))
        if "hit_side" in values and current.get("hit_side") != row.get("hit_side"):
            changed += ("hit_side",)
        out.append(CurrentShot(ident, current, "edited", dict(row), changed))
    for ident, entry in overlay.items():
        if entry["op"] == "add":
            values = dict(entry["values"])
            out.append(CurrentShot(ident, values, "added", None, tuple(EDITABLE_FIELDS)))
    return out


def current_shots(tracking: Mapping, point_number: int | None = None) -> list[CurrentShot]:
    """The shots as corrected, each point's renumbered in time order.

    Args:
        tracking: `MatchRecord.tracking` of a tracked match.
        point_number: Only this point's shots (deleted ones included, at
            the end); every point's live shots when omitted.

    Returns:
        The shots. Live shots carry `shot_number` 1..n in time order within
        their point; deleted shots keep the tracker's number.
    """
    shots = _shots_with_ids(tracking)
    live: dict[int, list[CurrentShot]] = {}
    deleted = []
    for shot in shots:
        if point_number is not None and int(shot.row["point_number"]) != int(point_number):
            continue
        if shot.status == "deleted":
            deleted.append(shot)
        else:
            live.setdefault(int(shot.row["point_number"]), []).append(shot)
    out = []
    for number in sorted(live):

        def when(shot: CurrentShot) -> tuple:
            """Time order, the tracker's own numbering breaking ties."""
            moment = shot.row.get("video_time")
            return (math.inf if moment is None else float(moment), shot.row["shot_number"])

        for position, shot in enumerate(sorted(live[number], key=when), start=1):
            row = {**shot.row, "shot_number": position}
            out.append(CurrentShot(shot.id, row, shot.status, shot.original, shot.changed))
    if point_number is not None:
        out.extend(sorted(deleted, key=lambda s: s.row["shot_number"]))
    return out


def corrected_rows(tracking: Mapping) -> list[dict]:
    """The tracker's shot rows with every correction applied.

    Args:
        tracking: `MatchRecord.tracking` of a tracked match.

    Returns:
        RawShotRow-shaped dicts in point order, each point's shots in time
        order and renumbered; deleted shots left out. The tracker's own
        rows when nothing was corrected.
    """
    if not (tracking.get("corrections") or {}).get("shots"):
        return [dict(row) for row in tracking.get("shots") or []]
    return [{name: shot.row.get(name) for name in _ROW_FIELDS} for shot in current_shots(tracking)]


def _names(tracking: Mapping) -> tuple[str, str]:
    """(host, guest) display names, from the tracking block's settings."""
    settings = tracking.get("settings") or {}
    host, guest = settings.get("host_name"), settings.get("guest_name")
    if not host or not guest:
        raise CorrectionError("This tracked match does not name both players.")
    return host, guest


def _check_values(values: Mapping, tracking: Mapping, *, adding: bool) -> dict:
    """Validates a set of shot values, returning them cleaned.

    Raises:
        CorrectionError: On an unknown field or a value outside its
            vocabulary.
    """
    unknown = sorted(set(values) - set(EDITABLE_FIELDS))
    if unknown:
        raise CorrectionError(f"These fields cannot be corrected: {', '.join(unknown)}.")
    if adding and values.get("video_time") is None:
        raise CorrectionError("An added shot needs its time (video_time).")
    if adding and not values.get("player"):
        raise CorrectionError("An added shot needs its hitter (player).")
    cleaned = dict(values)
    if "video_time" in values:
        try:
            moment = float(values["video_time"])
        except (TypeError, ValueError) as error:
            raise CorrectionError("video_time must be a number of seconds.") from error
        low, high = (tracking.get("range") or [0.0, math.inf])[:2]
        if not math.isfinite(moment) or moment < 0 or not (low - 1.0 <= moment <= high + 1.0):
            raise CorrectionError(f"video_time {moment} is outside the tracked video.")
        cleaned["video_time"] = round(moment, 4)
    if "player" in values and values["player"] not in _names(tracking):
        raise CorrectionError(f"player must be one of the two players, not {values['player']!r}.")
    for name, allowed in (
        ("stroke", VALID_STROKES),
        ("result", VALID_RESULTS),
        ("shot_type", VALID_SHOT_TYPES),
    ):
        if name in values and values[name] not in allowed:
            raise CorrectionError(f"{name} must be one of {', '.join(allowed)}.")
    return cleaned


def _side_of(player: str, point_rows: Iterable[Mapping], fallback: str | None) -> str | None:
    """The end a player stood at in a point, or the other end from `fallback`."""
    for row in point_rows:
        if row.get("player") == player and row.get("hit_side") in ("near", "far"):
            return row["hit_side"]
    if fallback in ("near", "far"):
        return "far" if fallback == "near" else "near"
    return None


@dataclass
class CorrectionResult:
    """What one batch of corrections did to a point.

    Attributes:
        point: The point record, its derived fields regenerated.
        shots: The point's shots as now corrected (`current_shots`).
        entries: The history entries this batch appended.
        winner_basis: How who-won was settled: "corrected_ending" (a
            person stated the last shot's result, so the winner follows),
            "unchanged" (the corrections did not change it), "cleared" (it
            would have changed on the tracker's own ending, so it is
            unknown until a person chooses), "kept_confirmed" (a person
            had confirmed the point and the corrections agree), or
            "reflagged" (they contradict the confirmation, so the point is
            flagged again).
        notes: Plain sentences for the reviewer.
    """

    point: PointRecord
    shots: list[CurrentShot]
    entries: list[dict] = field(default_factory=list)
    winner_basis: str = "unchanged"
    notes: list[str] = field(default_factory=list)


def find_point(record: MatchRecord, source_point_number: int) -> PointRecord:
    """The staged point a tracker serve attempt became.

    Args:
        record: The staged match.
        source_point_number: The attempt number (`PointRecord.source_point_number`).

    Returns:
        The point.

    Raises:
        CorrectionError: If no staged point has that number.
    """
    for set_record in record.sets:
        for point in set_record.points:
            if point.source_point_number == int(source_point_number):
                return point
    raise CorrectionError(f"No staged point comes from tracker point {source_point_number}.")


def _snapshot(point: PointRecord) -> dict:
    """The point's derived fields and review state, for the history."""
    data = {name: getattr(point, name) for name in _DERIVED}
    data["needs_review"] = point.needs_review
    data["confirmed_by"] = point.confirmed_by
    return data


def _regenerate(rows: list[dict], host: str, number: int) -> PointRecord:
    """The point reconstruction now derives from the corrected rows.

    When the whole-match reconstruction does not stage this attempt as a
    point of its own (it was folded or excluded there), the point is
    rebuilt from its own shots alone.

    Args:
        rows: Every corrected shot row (`corrected_rows`).
        host: The tracked player's display name.
        number: The attempt number being corrected.

    Returns:
        The regenerated point. The caller (`correct_shots`) refuses any
        correction that would leave the point with no live shot, and
        `rows` are those same live shots, so `own` is never empty and
        `reconstruct_point` (which returns None only for no shots) always
        returns a point.
    """
    shots = [RawShotRow(**row) for row in rows]
    result = reconstruct.reconstruct_all(shots, host, **TRACKER_RULES)
    for set_record in result.sets:
        for point in set_record.points:
            if point.source_point_number == number:
                return point
    own = [shot for shot in shots if shot.point_number == number]
    rebuilt = reconstruct.reconstruct_point(number, own, host)
    return reconstruct._to_point_record(rebuilt, 0, 0, False)


def _fits_serve(point: PointRecord, pair: tuple[bool, str]) -> bool:
    """Whether a regenerated (winner, ending) obeys the confirmation rules.

    The same check a person's confirmation must pass (`review.check_outcome`):
    the pair agrees with itself and the ending can happen on the side of the
    serve the point now has. Called only when a person stated how the last
    shot landed, so the pair is never unknown: a stated (or added, "In" by
    default) last result always names a winner and an ending.

    Args:
        point: The point, with its corrected serve facts already applied.
        pair: (point_won, point_end_type) regenerated from the shots.

    Returns:
        True when the pair may be staged.
    """
    won, end_type = pair
    try:
        review.check_outcome(point, end_type, won)
    except review.ConfirmationError:
        return False
    return True


def correct_shots(
    record: MatchRecord,
    source_point_number: int,
    operations: Iterable[Mapping],
    *,
    by: str,
    reason: str | None = None,
    now: Callable[[], str] | None = None,
) -> CorrectionResult:
    """Applies a batch of event corrections to one tracked point.

    All or nothing: every operation is checked against a copy first, and
    the record is changed only when all of them apply.

    Operations (each a mapping with "op"):

    * `{"op": "edit", "shot": id, "values": {...}}` - change any of
      `EDITABLE_FIELDS`. A changed hitter also moves the shot to the end
      that player stood at in this point.
    * `{"op": "delete", "shot": id, "kind": "false" | "bounce"}` - the
      tracker's shot was no event at all, or was a bounce taken for a hit.
    * `{"op": "add", "values": {...}}` - a shot the tracker missed; needs
      `video_time` and `player`.
    * `{"op": "revert", "shot": id}` - back to the tracker's own values
      (an added shot is removed).

    Args:
        record: A staged tracked match; changed in place on success.
        source_point_number: The point's tracker attempt number.
        operations: The corrections, applied in order.
        by: Who made them, for the audit history.
        reason: Why, optionally - kept in each history entry.
        now: Clock for the history (tests inject one).

    Returns:
        What the batch did.

    Raises:
        CorrectionError: If the match is not tracked, the point unknown, an
            operation malformed, or the point would be left with no shots.
    """
    tracking = _require_tracked(record)
    point = find_point(record, source_point_number)
    number = int(source_point_number)
    if not by or not str(by).strip():
        raise CorrectionError("Say who made the correction (by).")
    operations = list(operations)
    if not operations:
        raise CorrectionError("No corrections were given.")
    stamp = (now or _utc_now)()
    host, _guest = _names(tracking)

    working = copy.deepcopy(tracking)
    block = _block(working)
    overlay = block["shots"]
    own_ids = {
        shot_id(row["point_number"], row["shot_number"]): row
        for row in working["shots"]
        if int(row["point_number"]) == number
    }
    entries = []
    for operation in operations:
        kind = operation.get("op")
        if kind not in OPERATIONS:
            raise CorrectionError(f"Unknown correction {kind!r} (expected one of {OPERATIONS}).")
        before_rows = {s.id: s for s in current_shots(working, number)}
        ident = operation.get("shot")
        if kind != "add" and ident not in before_rows:
            raise CorrectionError(f"Point {number} has no shot {ident!r}.")
        before = None if ident is None else before_rows[ident]
        if kind == "add":
            values = _check_values(operation.get("values") or {}, working, adding=True)
            index = 1 + sum(1 for key in overlay if key.startswith(f"p{number}a"))
            ident = f"p{number}a{index}"
            while ident in overlay:
                index += 1
                ident = f"p{number}a{index}"
            live = [s.row for s in before_rows.values() if s.status != "deleted"]
            template = live[0] if live else {}
            row = {name: None for name in _ROW_FIELDS}
            row.update(
                point_number=number,
                shot_number=0,
                shot_type="in_play",
                stroke="Unclear",
                result="In",
                source_part=template.get("source_part", 0),
            )
            row.update(values)
            row["hit_side"] = _side_of(row["player"], live, None)
            overlay[ident] = {"op": "add", "point_number": number, "values": row}
            after = row
        elif kind == "edit":
            if before.status == "deleted":
                raise CorrectionError(f"Shot {ident} was deleted; revert it before editing.")
            values = _check_values(operation.get("values") or {}, working, adding=False)
            if not values:
                raise CorrectionError(f"No values were given for shot {ident}.")
            if before.status == "added":
                row = {**overlay[ident]["values"], **values}
                if "player" in values:
                    others = [
                        s.row
                        for s in before_rows.values()
                        if s.id != ident and s.status != "deleted"
                    ]
                    row["hit_side"] = _side_of(row["player"], others, row.get("hit_side"))
                overlay[ident]["values"] = row
                after = row
            else:
                original = own_ids[ident]
                stored = dict((overlay.get(ident) or {}).get("values") or {})
                stored.update(values)
                if "player" in values:
                    if values["player"] == original.get("player"):
                        stored.pop("hit_side", None)
                    else:
                        others = [
                            s.row
                            for s in before_rows.values()
                            if s.id != ident and s.status != "deleted"
                        ]
                        stored["hit_side"] = _side_of(
                            values["player"], others, original.get("hit_side")
                        )
                overlay[ident] = {"op": "edit", "point_number": number, "values": stored}
                after = {**original, **stored}
        elif kind == "delete":
            delete_kind = operation.get("kind", "false")
            if delete_kind not in DELETE_KINDS:
                raise CorrectionError(f"kind must be one of {DELETE_KINDS}.")
            if before.status == "added":
                overlay.pop(ident)
            else:
                overlay[ident] = {"op": "delete", "point_number": number, "kind": delete_kind}
            after = None
        else:  # revert
            overlay.pop(ident, None)
            after = own_ids.get(ident)
        if not any(s.status != "deleted" for s in current_shots(working, number)):
            raise CorrectionError(
                f"Point {number} would be left with no shots. A stretch that is not a point "
                "is marked in the benchmark labeller, not here."
            )
        entry = {
            "seq": len(block["history"]) + 1,
            "at": stamp,
            "by": str(by).strip(),
            "action": kind,
            "shot": ident,
            "point_number": number,
            "before": None if before is None or before.status == "deleted" else dict(before.row),
            "after": None if after is None else dict(after),
            "reason": reason,
        }
        if kind == "delete":
            entry["kind"] = operation.get("kind", "false")
        block["history"].append(entry)
        entries.append(entry)

    rows = corrected_rows(working)
    regenerated = _regenerate(rows, host, number)
    memo = block["points"].setdefault(str(number), {"original": _snapshot(point)})
    live = [s for s in current_shots(working, number) if s.status != "deleted"]
    last = live[-1]
    # A result a person set - even to the value the tracker had - states
    # how the point ended; the winner may then follow from the shots.
    ending_stated = last.status == "added" or "result" in (
        (overlay.get(last.id) or {}).get("values") or {}
    )

    before_point = _snapshot(point)
    point.is_serving = regenerated.is_serving
    point.first_serve_in = regenerated.first_serve_in
    point.second_serve_in = regenerated.second_serve_in
    notes = []
    derived_pair = (regenerated.point_won, regenerated.point_end_type)
    if point.confirmed_by is not None and not point.needs_review:
        consistent = regenerated.point_won == point.point_won
        if consistent:
            # The confirmed ending must still fit the corrected serve facts
            # under the same rules a confirmation obeys (review.apply_outcome):
            # a corrected server can make a confirmed ace impossible, and the
            # serve-in fields are brought back in step with the ending.
            try:
                review.apply_outcome(
                    point, point.point_end_type, point.point_won, point.net_approach
                )
            except review.ConfirmationError:
                consistent = False
        if consistent:
            basis = "kept_confirmed"
        else:
            basis = "reflagged"
            point.needs_review = True
            point.confirmed_by = None
            notes.append(
                "The corrected shots now say the other player won this point, which "
                "contradicts its confirmation: it is flagged again for you to decide."
                if regenerated.point_won != point.point_won
                else "The corrected shots change who served, and the confirmed ending "
                "cannot happen on that side of the serve: it is flagged again for you "
                "to decide."
            )
    else:
        point.net_approach = regenerated.net_approach
        if ending_stated and _fits_serve(point, derived_pair):
            basis = "corrected_ending"
            point.point_won, point.point_end_type = derived_pair
        elif ending_stated:
            basis = "cleared"
            point.point_won, point.point_end_type = None, None
            notes.append(
                "The stated ending does not fit who served this point under the scoring "
                "rules: who won is now unknown - choose it."
            )
        elif derived_pair == (point.point_won, point.point_end_type):
            basis = "unchanged"
        else:
            basis = "cleared"
            point.point_won, point.point_end_type = None, None
            notes.append(
                "These corrections change what the tracker's own ending would mean, and "
                "nobody has stated how the last shot landed: who won is now unknown - "
                "choose it, or set the last shot's result."
            )
    memo["current"] = _snapshot(point)
    memo["winner_basis"] = basis
    memo["updated"] = stamp
    for entry in entries:
        entry["point_before"] = before_point
        entry["point_after"] = memo["current"]
    record.tracking = working
    logger.info(
        "Corrected %d event(s) in tracker point %d (%s); winner %s.",
        len(entries),
        number,
        ", ".join(e["action"] for e in entries),
        basis,
    )
    return CorrectionResult(
        point=point,
        shots=current_shots(working, number),
        entries=entries,
        winner_basis=basis,
        notes=notes,
    )


def history(tracking: Mapping | None, point_number: int | None = None) -> list[dict]:
    """The audit history of corrections, oldest first.

    Args:
        tracking: `MatchRecord.tracking`.
        point_number: Only this point's entries when given.

    Returns:
        Copies of the history entries.
    """
    entries = ((tracking or {}).get("corrections") or {}).get("history") or []
    return [
        dict(entry)
        for entry in entries
        if point_number is None or int(entry["point_number"]) == int(point_number)
    ]
