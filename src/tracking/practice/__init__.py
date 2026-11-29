"""Practice sessions: one player hitting against a wall, tracked and checked.

The match tracker assumes a singles match - a calibrated court, two
players, serves, points, games and sets. A wall session has one player, a
wall that returns the ball, perhaps no court lines, and no score. This
package reuses the tracker's readers and detectors (video and PTS index,
the person and pose models, the ball detector and linker, the audio onset
reader, the `StrokeClassifier` seam) and replaces its match logic:

* `ground` - optional floor calibration (floor marks, court keypoints or
  automatic), else image space only, said plainly;
* `player` - one player followed, everyone else ignored;
* `events` - hits, wall rebounds, ground bounces and rallies, in image
  space, confirmed by sound;
* `strokes` - forehand / backhand / volley / overhead through the
  `StrokeClassifier` seam, with the side reported even when the stroke is
  not;
* `session` - the staged JSON (never SQL; no review gate, since nothing
  is scored) with consistency stats and what could not be measured;
* `truth` - the player's own notes on a scripted session, and an
  evaluator that scores the tracker against them;
* `pipeline` - the front door (`scripts/track_practice.py`).

See `docs/practice-sessions.md` for how to film, run and validate.
"""
