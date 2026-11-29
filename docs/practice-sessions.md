# Practice sessions: wall practice, tracked and checked

Rally AI's tracker (`src/tracking/`) was built for a singles match: a calibrated
court, two players, serves, points, games and sets. A session hitting against a
wall has none of that - one player, a wall that returns the ball, maybe no court
lines, no score. **Practice mode** (`src/tracking/practice/`,
`scripts/track_practice.py`) reads such a session for what it does have: hits,
rallies, strokes and rhythm. And because you can script a wall session ("30
forehands, then 30 backhands") and count it yourself, it is also the one place
the tracker can be **checked against an answer you know** (`scripts/eval_practice.py`).

> Status: built and tested on synthetic sessions only. No wall footage existed
> when this was written, so every threshold is a first guess. The first real
> sessions, scored against your notes, are how they get measured.

## 1. How to film

The code reads the ball's path in the picture, so the camera position matters
more than resolution.

- **Behind you and a little to one side, facing the wall.** Phone on a tripod or a
  fence mount, about 2-4 m behind where you stand, offset to one side by about a
  metre so your body does not hide the ball at contact.
- **High: 1.5-2 m.** Practice mode tells "going to the wall" from "coming back"
  by the ball moving up or down the picture. That holds while the ball is below
  the camera, so the higher the better. A fence mount at head height or above is
  ideal; a tripod at waist height is not.
- **Everything in frame, all the time:** your whole body including your feet,
  the floor between you and the wall, and the wall up to about 2 m (where the
  ball strikes it). If your feet leave the bottom of the frame, those hits get
  no position (it says so).
- **Landscape, 1080p, 60 fps, steady.** 4K works but is slower to read (frames
  are scaled to 1280 px wide anyway, `--process-width`); 60 fps matters more
  than resolution - at 30 fps contact is often between frames.
- **A yellow ball, good light.** The ball detector looks for moving
  yellow-green. Indoor light that turns the ball orange, or a yellow wall, will
  hurt.
- **Keep the sound on.** Wall audio is clean - racket, wall, floor - and it
  confirms and times hits. Do not play music.
- **Only you in the frame, ideally.** Other people are ignored (the largest,
  steadiest person is followed as you), but someone walking between you and the
  camera will cost hits.

### Optional: tape on the floor (positions in metres)

Without calibration everything is in image space: hits, rallies, strokes and
timing work, but **where you stood is not measured, and no speeds are given
either way** (see section 5). To get your position in metres, put down **four
pieces of tape on the floor forming a rectangle at least 1 m on each side** (2 m
x 1.5 m is better), between you and the wall and fully in view, and measure
them. Then click the four corners on a full-size frame and write a
`marks.json`:

```json
{
  "image_size": [1920, 1080],
  "marks": [
    {"name": "near left",  "image": [612, 905], "metres": [-1.0, 4.0]},
    {"name": "near right", "image": [1290, 902], "metres": [1.0, 4.0]},
    {"name": "far right",  "image": [1180, 640], "metres": [1.0, 6.0]},
    {"name": "far left",   "image": [705, 642],  "metres": [-1.0, 6.0]}
  ]
}
```

Suggested frame: **x along the wall (to the camera's right), y = distance from
the wall** - then your reported y is how far from the wall you hit. Tape on the
*wall* does not help: the calibration is of the floor. Marks that disagree with
each other by more than 15 cm (median) are refused, with the reason. If enough
of a real court is visible you can instead click court keypoints (`--keypoints`,
same file as `track_match.py`); automatic court calibration is also tried
(it rarely works at a wall; `--no-auto-calibration` skips it).

## 2. The session protocol

1. Start recording. Say each block aloud before it starts ("forehands") - for
   your own notes when you look back; the code does not listen for it.
2. **Forehands:** 30 forehands only. Restart with a drop-feed after a miss.
3. **Backhands:** 30 backhands only.
4. Optionally **volleys:** 20.
5. **Free hitting:** 2-3 minutes, anything.
6. Pause a few seconds between blocks (catch the ball, stand still) - it makes
   the block starts easy to find in the video.

During or right after each block, note: **how many hits** (every time the racket
struck the ball, misses included) and **how many misses** (hits that did not come
back to you). Afterwards, find each block's start in the video player.

## 3. How to run

```
python scripts/track_practice.py wall.mp4
python scripts/track_practice.py wall.mp4 --hand left --floor-marks marks.json --truth truth.json
python scripts/track_practice.py wall.mp4 --start 0:30 --end 12:00 --no-pose
```

| Option | What it does |
|---|---|
| `--start`, `--end` | The stretch to read, seconds or `m:ss`. |
| `--hand left` | You hold the racket in your left hand. **Wrong hand = every forehand and backhand swapped.** |
| `--floor-marks`, `--keypoints` | Floor calibration (section 1). |
| `--no-pose` | Strokes from the ball alone: faster, more unknowns. |
| `--truth truth.json` | Score the session against your notes straight away (section 4). |
| `--out-dir` | Where to write the session (default below). |
| `--force` | Read again even if this video and range were already done. |

It is slow: on the laptop it was measured on, about **6x the video's length**
at 1280 px with `--no-pose` (30 s of 1080p took ~3 minutes), more with pose.
A 12-minute session is roughly an hour. A finished session is not redone unless
`--force`.

**Output:** `<video name>_<start>-<end>.practice.json` in
`%LOCALAPPDATA%\rally-ai\practice\` (next to the model weights, outside the
repository - it is personal data from your footage). It is staged JSON only:
never written to the database, and with no review step, because nothing in it
is scored. It holds:

- `hits` - each with its time, how it was found (`measured` = a turn seen in
  the ball's path, `interpolated` = in a short unseen stretch, `inferred` =
  concluded, e.g. the ball reappeared already on its way to the wall), a
  confidence, cues (`audio` = a sound confirmed it), the stroke (with its own
  provenance and reason) and the **side** (forehand/backhand), the bounce
  status, and with calibration your position;
- `walls`, `bounces`, `rallies`, `unclassified` (turns read as nothing, with the
  reason);
- `stats` - hits per rally, longest rally, stroke and side counts, tempo
  between hits (median, IQR, coefficient of variation), hit-to-wall time, and
  with calibration where you stood and how much that varied;
- `not_measured` - what this session could not measure, in sentences;
- `notes` - model fallbacks, calibration attempts, anything weak.

**Unknown stays unknown.** A stroke the code cannot name is counted as
`unknown`, not folded into a guess. A hit whose bounce was not settled still
has its side, so forehand/backhand counts do not depend on it.

## 4. Ground truth: filling in the truth file

Write `truth.json` from your notes:

```json
{
  "video": "wall_2026-12-01.mp4",
  "handedness": "right",
  "blocks": [
    {"label": "forehands", "stroke": "forehand", "start": "0:42", "hits": 30, "misses": 2},
    {"label": "backhands", "stroke": "backhand", "start": "3:55", "end": "7:10", "hits": 30, "misses": 4},
    {"label": "volleys",   "stroke": "volley",   "start": "7:40", "hits": 20},
    {"label": "free",      "stroke": "mixed",    "start": "9:05", "end": "11:30"}
  ]
}
```

- `start` (required): seconds or `m:ss`/`h:mm:ss` off the video player, just
  before the block's first hit. **Spoken cues are not detected** - robust speech
  recognition is not part of this project - so you write the times.
- `end` (optional): defaults to the next block's start, or the end of the video.
  Leave out the pauses between blocks if you can.
- `stroke`: `forehand`, `backhand`, `forehand_volley`, `backhand_volley`,
  `volley` (either side), `overhead`, or `mixed` (no stroke truth - free hitting).
- `hits` / `misses`: optional; leave a count out and it is simply not scored.
- `hit_times` (optional, a list of times): if you mark each hit from the video,
  hit detection is scored hit by hit rather than by count. Even one block marked
  this way is worth a lot.

**Do not fill in anything you did not count.** The evaluator never infers truth.

## 5. Reading the validation report

```
python scripts/eval_practice.py <session>.practice.json truth.json --out report.json
```

Per block:

- **hits: recall / precision.** With only a count these are *upper bounds*:
  matched = min(detected, true), so a missed hit and a phantom one cancel out.
  `count_error` says how far off the count was. With `hit_times` they are exact
  (one-to-one matching within `--tolerance`, default 0.25 s).
- **strokes:** `named correctly / named` is accuracy *when the tracker spoke*;
  `unknown` is how often it abstained. Read them together: a tracker that names
  little can look accurate. `side right` scores forehand vs backhand alone.
- **tempo:** median and IQR of the time between detected hits. A scripted block
  is hit at a steady rhythm, so a wide IQR points at missed or phantom hits.
- **timing error** (with `hit_times`): median gap between a detected hit and the
  true one.
- **rallies vs misses + 1:** informational - a miss is not the only way a rally
  restarts.
- **not scored:** blocks without counts, mixed blocks, or blocks only partly in
  the tracked range (those are also left out of the totals).

`--measured-only` scores only hits seen in the picture, to check the detector
without the inferred ones. The report scores *this* session: one player, one
wall, one light. Do not read it as the tracker's accuracy in general.

## 6. What practice mode does not do (yet)

- **No ball speed** with or without calibration: the ball is in the air between
  racket and wall, and the wall's position is not part of the floor calibration.
  (A follow-up could add the wall's distance as an input.)
- **No spin**, no shot quality, no where-it-hit-the-wall.
- **Wall rebounds are mostly inferred.** Seen from behind, the far ball barely
  moves in the picture, so the rebound is placed at the ball's slowest point
  after the hit (`inferred`, 0.15 s uncertainty) unless a sound or a visible
  turn fixes it. On cross-body flights that estimate was up to 0.3 s off on
  synthetic paths; hit-to-wall times are indicative only.
- **A miss is not told from a catch** - a rally just ends when the ball is lost.
- **Racket vs wall by sound alone** is not attempted.
- **Learned stroke classifiers** plug in through the `strokes.StrokeClassifier`
  seam (`PracticeStages.stroke_classifier`); a match classifier will mostly say
  unknown here because no court position is given at a wall.
- **No web entry yet.** It would reuse `webapp/tracking_jobs.py`'s detached
  process runner; left as a follow-up to keep this change off the webapp and
  frontend.
