"""The one player: following whoever is practising, and ignoring everyone else.

A wall session has one player, filmed from behind, usually the largest
person in the picture. Other people - someone walking past, players on the
next court - must never become "the player". The rule, applied to every
frame the person detector ran on:

1. While a player is being followed, the detection that overlaps their
   last box the most continues them (padded-box overlap, as
   `players.PersonAssociator` matches).
2. Otherwise - at the start, or after the player was lost - the largest
   detection is taken, but only once the player's usual size is known if
   it is at least `min_size_share` of it, so a small figure in the
   background is never picked up just because the player stepped out of
   view.

Everything else is counted as ignored, not kept. Between two detections at
most `PlayerConfig.max_interpolation_seconds` apart the box is
interpolated and tagged so; across a longer gap there is no box.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..players import Box, PersonDetection
from ..provenance import Provenance


@dataclass(frozen=True)
class PlayerSighting:
    """Where the player was at one moment.

    Attributes:
        pts: The frame's timestamp, seconds.
        box: (x0, y0, x1, y1) processed-frame pixels.
        confidence: The detection's confidence (0.9 of the weaker of two
            for an interpolated box).
        provenance: `MEASURED` for a detection, `INTERPOLATED` between two.
    """

    pts: float
    box: Box
    confidence: float
    provenance: Provenance

    @property
    def height(self) -> float:
        """The box's height, pixels."""
        return self.box[3] - self.box[1]

    @property
    def feet(self) -> tuple[float, float]:
        """The middle of the box's lower edge, pixels."""
        return ((self.box[0] + self.box[2]) / 2, self.box[3])


def _area(box: Sequence[float]) -> float:
    """A box's area."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap(first: Sequence[float], second: Sequence[float], pad: float) -> float:
    """Intersection over union of two boxes, each grown by `pad` of its size."""

    def grown(box: Sequence[float]) -> tuple[float, float, float, float]:
        """The box grown on every side."""
        wide, tall = (box[2] - box[0]) * pad, (box[3] - box[1]) * pad
        return box[0] - wide, box[1] - tall, box[2] + wide, box[3] + tall

    one, two = grown(first), grown(second)
    left, top = max(one[0], two[0]), max(one[1], two[1])
    right, bottom = min(one[2], two[2]), min(one[3], two[3])
    shared = max(0.0, right - left) * max(0.0, bottom - top)
    union = _area(one) + _area(two) - shared
    return shared / union if union > 0 else 0.0


@dataclass
class PlayerTrack:
    """The practising player over a session.

    Implements `boxes_at`, so it can be handed to `ball.link_candidates` to
    discount candidates on the player's body, just as the match tracker's
    `PlayerTracks` is.

    Attributes:
        sightings: The detections kept as the player, in time order.
        detector_times: Every moment the detector ran - the denominator
            for how often the player was found.
        ignored: Detections that were not the player.
        source: The person detector's name.
        max_interpolation_seconds: Longest gap bridged by interpolation.
    """

    sightings: tuple[PlayerSighting, ...]
    detector_times: tuple[float, ...]
    ignored: int
    source: str
    max_interpolation_seconds: float
    _times: list[float] = field(default_factory=list, repr=False, compare=False)

    def at(self, pts: float) -> PlayerSighting | None:
        """Gives the player at a moment.

        Args:
            pts: The moment, seconds.

        Returns:
            The detection at that moment (to a millisecond), an
            interpolated box between two close detections, or None.
        """
        if not self._times:
            self._times.extend(s.pts for s in self.sightings)
        times = self._times
        after = bisect.bisect_left(times, pts - 1e-3)
        if after < len(times) and abs(times[after] - pts) <= 1e-3:
            return self.sightings[after]
        if after == 0 or after == len(times):
            return None
        first, second = self.sightings[after - 1], self.sightings[after]
        if second.pts - first.pts > self.max_interpolation_seconds:
            return None
        share = (pts - first.pts) / (second.pts - first.pts)
        box = tuple(float(a + (b - a) * share) for a, b in zip(first.box, second.box))
        return PlayerSighting(
            pts, box, 0.9 * min(first.confidence, second.confidence), Provenance.INTERPOLATED
        )

    def boxes_at(self, pts: float) -> list[Box]:
        """The player's box at a moment, as `ball.link_candidates` asks.

        Args:
            pts: The moment, seconds.

        Returns:
            Zero or one boxes.
        """
        found = self.at(pts)
        return [] if found is None else [found.box]

    def nearest(self, pts: float, within: float) -> PlayerSighting | None:
        """The player at a moment, or the closest detection within `within`.

        Args:
            pts: The moment, seconds.
            within: How far in time a detection may be.

        Returns:
            A sighting, or None.
        """
        found = self.at(pts)
        if found is not None or not self.sightings:
            return found
        # `at` has filled the timestamp cache by now.
        index = int(np.argmin(np.abs(np.asarray(self._times) - pts)))
        best = self.sightings[index]
        return best if abs(best.pts - pts) <= within else None

    def quality(self) -> dict:
        """How well the player was followed.

        Returns:
            Detector runs, the share with the player found, mean confidence
            and how many other people were ignored.
        """
        runs = len(self.detector_times)
        return {
            "detector_frames": runs,
            "found": round(len(self.sightings) / runs, 3) if runs else 0.0,
            "mean_confidence": (
                round(float(np.mean([s.confidence for s in self.sightings])), 3)
                if self.sightings
                else 0.0
            ),
            "others_ignored": self.ignored,
            "source": self.source,
        }


class PlayerFollower:
    """Builds a `PlayerTrack` one detector frame at a time.

    Attributes:
        min_size_share: A new player (none being followed) must be at least
            this share of the player's usual box area once that is known.
        match_iou: Least padded overlap that continues the followed player.
        match_pad: Boxes are grown by this share of their size before the
            overlap is measured.
        lost_seconds: A followed player unseen for this long is lost.
    """

    def __init__(
        self,
        source: str,
        min_confidence: float = 0.1,
        match_iou: float = 0.15,
        match_pad: float = 0.5,
        lost_seconds: float = 1.5,
        min_size_share: float = 0.4,
        max_interpolation_seconds: float = 0.6,
    ) -> None:
        """Initializes the follower.

        Args:
            source: The person detector's name, kept as provenance.
            min_confidence: Detections below this are ignored.
            match_iou: See the class attributes.
            match_pad: See the class attributes.
            lost_seconds: See the class attributes.
            min_size_share: See the class attributes.
            max_interpolation_seconds: Longest gap the track bridges.
        """
        self.source = source
        self.min_confidence = min_confidence
        self.match_iou = match_iou
        self.match_pad = match_pad
        self.lost_seconds = lost_seconds
        self.min_size_share = min_size_share
        self.max_interpolation_seconds = max_interpolation_seconds
        self._sightings: list[PlayerSighting] = []
        self._times: list[float] = []
        self._ignored = 0

    def _usual_area(self) -> float | None:
        """Median area of the last 50 boxes kept, once there are five."""
        if len(self._sightings) < 5:
            return None
        return float(np.median([_area(s.box) for s in self._sightings[-50:]]))

    def update(self, pts: float, detections: Sequence[PersonDetection]) -> PlayerSighting | None:
        """Takes one detector frame.

        Args:
            pts: The frame's timestamp, seconds; must not go backwards.
            detections: The people found in it.

        Returns:
            The sighting kept as the player, or None.
        """
        self._times.append(pts)
        people = [d for d in detections if d.confidence >= self.min_confidence]
        if not people:
            return None
        last = self._sightings[-1] if self._sightings else None
        chosen = None
        if last is not None and pts - last.pts <= self.lost_seconds:
            scores = [_overlap(last.box, d.box, self.match_pad) for d in people]
            best = int(np.argmax(scores))
            if scores[best] >= self.match_iou:
                chosen = people[best]
        if chosen is None:
            largest = max(people, key=lambda d: _area(d.box))
            usual = self._usual_area()
            if usual is None or _area(largest.box) >= self.min_size_share * usual:
                chosen = largest
        self._ignored += len(people) - (chosen is not None)
        if chosen is None:
            return None
        sighting = PlayerSighting(
            pts, tuple(float(v) for v in chosen.box), float(chosen.confidence), Provenance.MEASURED
        )
        self._sightings.append(sighting)
        return sighting

    def finish(self) -> PlayerTrack:
        """Returns the track built so far.

        Returns:
            The player's track.
        """
        return PlayerTrack(
            sightings=tuple(self._sightings),
            detector_times=tuple(self._times),
            ignored=self._ignored,
            source=self.source,
            max_interpolation_seconds=self.max_interpolation_seconds,
        )
