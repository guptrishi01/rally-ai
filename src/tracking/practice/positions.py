"""What a practice session's positions are measured in, said one way everywhere.

The laptop's session card (`webapp.practice.session_summary`) and the
skeleton overlay's manifest (`outputs.practice_overlay`) both state it, and
they must agree: a session placed on a calibrated floor has positions in
metres, any other is image space only. The answer is read from the staged
session's own calibration block (`ground.GroundResult.to_dict`), never
assumed - so it is exactly as true as what the tracker recorded.

Deliberately free of OpenCV and NumPy: the web server reads it on every
status poll.
"""

from __future__ import annotations

from collections.abc import Mapping

IMAGE_SPACE = "image space"

# ground.MODE_* -> where the metres came from, in the player's words.
_SOURCES = {
    "floor_marks": "metres on the floor, from your floor marks",
    "court_keypoints": "metres on the court, from the court keypoints clicked by hand",
    "court_auto": "metres on the court, from automatic court calibration",
}


def positions_statement(session: Mapping) -> str:
    """What the session's positions are in, for a person.

    Args:
        session: A staged practice session (or any mapping with its
            ``calibration`` block).

    Returns:
        ``"image space"`` when no floor plane was fitted; otherwise
        "metres on the ..." naming the calibration that placed them.
    """
    calibration = session.get("calibration") or {}
    plane = calibration.get("plane") if isinstance(calibration, Mapping) else None
    if not plane:
        return IMAGE_SPACE
    mode = plane.get("mode") if isinstance(plane, Mapping) else None
    return _SOURCES.get(mode or calibration.get("mode"), "metres, from a floor calibration")
