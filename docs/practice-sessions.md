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

## 6. Watching it back: the skeleton overlay

```
python scripts/render_practice.py <session>.practice.json wall.mp4 --out C:/clips/wall.mp4
python scripts/render_practice.py <session>.practice.json wall.mp4 --longest-rallies 3
python scripts/render_practice.py <session>.practice.json wall.mp4 --start 1:30 --end 2:10 --all
```

Draws your body as joints and limbs, the ball, each hit with the stroke the
session recorded, and a running panel (hits so far, forehand / backhand /
side not told, the current rally's length) over the recording. By default
only the rallies are rendered (1 s either side, a title card between);
`--all` renders the range continuously. `--pose-stride N` runs the pose model
on every N-th rendered frame (default 2) and `--height` sets the output height
(default 720, never upscaled).

- **Solid** joints and limbs: the pose model found them in that frame.
  **Dashed / rings / `~`**: interpolated between two pose frames at most
  0.25 s apart that both found that joint. A joint the model was unsure of
  is not drawn, and a limb needs both ends. No tracked player box, or nobody
  found: no skeleton.
- Pose runs only on the player's box as the session tracked it, so the
  session must hold its per-frame tracks (`tracks`, written by
  `track_practice.py` since the overlay was added; track an older session
  again with `--force`).
- **No ball speed** is shown, as nowhere in practice mode.
- Output: outside the repository, or under the git-ignored `data/media/`
  (default `data/media/practice/<session>.mp4`), with a manifest beside it
  (`<name>.json`: segments, pose counts, seconds per frame, decode check).

## From the phone: send, track and watch on the laptop (no command line)

The phone companion (docs/phone-companion.md) sends a practice video the same
way it sends a match: resumable 8 MB chunks, a SHA-256 per chunk and for the
whole file, carried on after the page is closed, the screen locks or the
Wi-Fi drops. At the top of the phone form a **Match | Practice** slider
chooses which; under it one line says what that means:

- **Match** - "Counts towards your statistics and the rest of the app."
- **Practice** - "Just for a look: its numbers are shown for this session only
  and never count towards your statistics."

Practice asks only for the date (today by default), an optional note and the
video. No opponent, result, score or export. One line says only you should be
in frame, and a tick says so (or that anyone else filmed agreed); the laptop
refuses to keep the video without it and the phone then asks for the tick -
nothing is sent again.

**On the laptop** (`webapp/practice.py`, `webapp/practice_api.py`,
`frontend/src/components/PracticeInbox.tsx` on the Overview, under the phone
panel), the video waits as *Ready to track* under **Wall practice**:

1. **Start** runs `scripts/track_practice.py` as a **detached OS process**
   (never a thread), the same mechanism as match tracking. Optional *first N
   minutes* (default 5; blank = the whole video) becomes `--end`; an hour of
   video is hours of CPU, so start short. Hand right/left. Progress is the
   tracker's own `[stage NN%]` lines.
2. When it finishes the card shows **this session's own numbers**: hits (and
   how each was found, and how many sound confirmed), rallies, longest and
   mean rally, strokes including the unconfident ones (shown as *stroke unknown*, as the overlay shows them), sides, time
   between hits and hit-to-wall time, how much of the video the ball and you
   were seen in, and the tracker's "not measured" sentences. Positions are
   image-space unless the floor was calibrated. **No ball speed is ever
   shown** - none is measured, and the server drops any key naming a speed.
3. **Render skeleton overlay** runs `scripts/render_practice.py` (detached
   again) on the N longest rallies (default 5; blank = every rally - rallies
   only, never the whole video) and the result plays in the page. Rendering
   was measured at ~0.25 s per frame (720p, 30 fps, pose every 2nd frame): the
   5 longest rallies take minutes, every rally of a 12-minute session roughly
   30-60 minutes. A session tracked before the overlay existed has no
   `tracks` and is refused; the renderer's `error: ...` sentence is shown as
   it is - press *Track again*.

**One heavy job at a time on the laptop**, across match tracking and
practice: while either runs, the other's Start says so (409). Nothing starts
by itself, and a stopped job waits for *Resume* (practice tracking keeps no
checkpoints, so Resume starts that range again). Start, Resume, Render and
Remove - and the practice list itself - answer **only the laptop** (403 to a
phone, paired or not). A practice session is **never a match**: no match,
set or point row, nothing in career stats, Statistics, the landscape, the
Journal or any match export. Everything lives under the git-ignored
`data/media/practice/<date>_wall_<id>/`: the verified video (moved there, not
copied, so a 10 GB file is not on disk twice), `upload-manifest.json`, the
session (`session/*.practice.json`), `track.log`, `skeleton-overlay.mp4` with
its manifest `skeleton-overlay.json`, and `render.log`. *Remove* deletes the
folder; the phone keeps its own video.

**Proven, and not:** a 6 GB file was sent through the real API over a real
HTTP socket, interrupted mid-chunk and resumed across a server restart, and
arrived with the same SHA-256 (`python scripts/companion_soak.py
--practice-http --size-gb 6`: 6.44 GB in 260 s, 23.6 MB/s on loopback, the
same SHA-256 at both ends; details in docs/phone-companion.md). That does
**not** prove a real iPhone's Safari: its memory with a multi-GB file, what
iOS does when the screen locks, or a real Wi-Fi drop. Those are tomorrow's
test.

### Tomorrow's test (checklist)

- [ ] On the laptop: `python webapp/app.py --lan`; open the printed address's
      Overview and press *Pair a phone*; scan the QR code with the iPhone.
- [ ] Film in **daylight**, phone fixed behind you (section 1); only you in
      frame.
- [ ] **Count your hits aloud** in blocks (section 2) and write the truth file
      afterwards (section 4) - that is what makes the session checkable.
- [ ] On the phone page: slide to **Practice**, check the line under it, pick
      the video, *Send to the laptop*.
- [ ] **Keep the phone awake and the page open** until it says *On the laptop*
      (plugged in, Auto-Lock off if you can). If it locks or the Wi-Fi drops,
      reopen the page and pick the same video - it carries on (iOS may
      give it another name on the second pick; the same size is enough,
      and the SHA-256 checks still apply).
- [ ] **Check the size the phone page shows** under the picked video against
      the size in Photos (swipe up on the video). If the page's is smaller,
      iOS compressed a copy for Safari - and may compress it differently
      after a reload, which a resumed upload refuses as "its size has
      changed". To send the original and keep resume working, save the video
      to Files first (Share > Save to Files) and pick it with *Choose File*.
      Not tried on a real iPhone yet.
- [ ] **The phone:** plugged in, Auto-Lock set to *Never* for the upload
      (Settings > Display & Brightness > Auto-Lock): a locked phone pauses
      it, and Safari may drop the page while locked.
- [ ] **The laptop:** plugged in, lid open. While chunks keep arriving the
      web app resets Windows' idle-sleep timer (`webapp/awake.py`), so an
      untouched laptop no longer sleeps mid-upload; it does nothing about a
      closed lid, and tracking afterwards is not covered - set sleep to
      *Never* while plugged in before pressing Start (as in match-day.md).
- [ ] On the laptop: *Wall practice* -> first 5 minutes -> **Start**. When it
      shows the numbers, **Render skeleton overlay** and watch it.
- [ ] Score it: `python scripts/eval_practice.py <session>.practice.json
      truth.json` (the session file is under `data/media/practice/<id>/session/`).

## 7. What practice mode does not do (yet)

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
