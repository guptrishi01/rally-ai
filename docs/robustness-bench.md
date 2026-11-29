# Robustness bench: how the tracker degrades away from its one tuning match

The independent tracker (`src/tracking/`) was tuned on **one** recording: one blue hard
court, daylight, one fence-mounted phone behind one baseline, 1920x1080 HEVC at ~60 fps
(`full_match_video (1).mp4`, 2026-08-21). No footage in other conditions exists yet, so
this bench makes short clips of that recording worse in named, controlled ways, tracks
them, and asks two questions of each:

1. **How much did the output change** against the unperturbed run of the same clip?
2. **Did the tracker say so?** A run that degrades and warns the reviewer is behaving
   correctly. A run that degrades silently is a bug.

Everything here is simulated. It bounds what to expect; it does not replace real footage
(see [capture-protocol.md](capture-protocol.md) for collecting that).

## How to run it

```
python scripts/robustness_bench.py calsweep <video> --window A=5258:5298 --window B=450:500 --out <dir>
python scripts/robustness_bench.py make     <video> --window A=5258:5298 --out <dir> [--variants ...]
python scripts/robustness_bench.py run      <video> --window A=5258:5298 --out <dir> [--variants ...]
python scripts/robustness_bench.py score    <video> --window A=5258:5298 --out <dir> \
    --reference <SwingVision export.xlsx> --clock-offset 1.99
```

`--out` must be outside the repository (the script refuses otherwise); the source video is
only read. `run` tracks one clip at a time and waits for `--min-free-mb` of free memory
before each. `run --restage` re-stages finished runs from their checkpoints (seconds) after
a change to notes or scoring.

* **Perturbations** (`src/tracking/perturb.py`, all unit-tested on synthetic frames):
  exposure/gamma and sensor noise (dusk, night), court-colour change by hue band (clay,
  green; the ball keeps its colour) and by whole frame (`clay-wholeframe`, the ball turns
  blue too), resolution (720p, 540p; 360p in the sweep), frame rate (30 fps), dropped
  frames with real timestamps kept (VFR), temporal motion blur, heavy x264 compression
  (CRF 38), camera creep plus wind shake (with and without 15 s chunks, so the tracker
  re-calibrates mid-clip), fixed roll plus crop, barrel lens distortion, and no sound.
* **Clips keep the source's clock** (`-output_ts_offset`), so a clip of 5258-5298 s has
  timestamps 5258-5298 s and compares with the source and the export directly.
* **Baselines.** `original` tracks the source itself with `--start/--end`. `identity` passes
  the clip through the bench's decode/encode with no change. Every other clip is compared
  with `identity`, which cancels the bench's own effect (see the noise floor below).
* **Ground truth for the court** (`src/tracking/robustness.py`). Every geometric
  perturbation is a known transform, so the court's true position in a degraded clip is the
  unperturbed calibration carried through it. Calibration error is reported in pixels of
  the 1080p source, at the clip's start and (using the last chunk's own calibration, read
  from its checkpoint) at its end.
* **Scoring.** Shots are paired within 0.5 s ("found") and within 0.15 s ("timed", the
  `eval_tracker` default); points are aligned with `evaluate.align_points`. A run is
  *degraded* when found recall or precision falls below 80%, an end with 3+ shots below
  67%, one-to-one points below 75%, the court is more than 6 px off (the tracker's own
  `drift_warn_px`), or nothing was staged. A warning counts as *said* only if the
  baseline run did not raise it too. These thresholds are a judgement, stated in
  `BenchThresholds`.
* All runs used `--no-pose` (strokes from the ball alone), so they are comparable and
  cheap; pose is not under test. The tracker's own default motion ball detector was used
  (no learned ball weights are pinned in this commit).

## Results (measured 2026-11-27)

Two windows of the reference recording, chosen to contain both ends' play:

* **A = 5258-5298 s** - a far-end first-serve fault, then a 12-shot rally (serve from the
  far end). 16 shots in the unperturbed run, 12 in the export.
* **B = 450-500 s** - two near-end-served rallies (8 and 9 shots). 17 shots in both.

Denominators are small (one or two points, 12-17 shots per window): read a single
missed shot as noise, a halving as signal. Every figure is agreement with another tracker
run, not accuracy; "vs export" is agreement with SwingVision's weak reference.

### 1. Calibration sweep (no tracking; 9 frames blended as `calibrate_video` does)

Cell = largest court-keypoint error against the true court, px of the 1080p source.
`abst` = calibration abstained (with the reason in brackets), `L` = the lens / bowed-line
warning fired, `P` = setup rated poor. Conditions flagged by the retraining check:
`D` darker, `B` brighter, `C` court colour, `R` lower resolution. Severity 1 is the variant
as run below; 0.5 / 1.5 / 2 scale it. (Hue severity 2 of `clay` is a 340-360 degree
rotation - back to blue - so it is correctly not flagged.) `creep` is judged at the clip's
end with a fresh calibration there: it measures re-calibration on a moving camera, not
the stale-calibration error (that is in the tracking table).

| variant | severity | window A | window B |
|---|---|---|---|
| dusk | 0.5 | 0.3 | 0.3 |
| dusk | 1 | 0.7 [D] | 0.7 [D] |
| dusk | 1.5 | abst (dark) [D] | abst (dark) [D] |
| dusk | 2 | abst (dark) [D] | abst (dark) [D] |
| night | 0.5 | 0.4 [D] | 0.5 [D] |
| night | 1 | abst (dark) [D] | abst (dark) [D] |
| night | 1.5 | abst (dark) [D] | abst (dark) [D] |
| night | 2 | abst (dark) [DC] | abst (dark) [DC] |
| clay | 0.5 | 0.2 [C] | 0.2 [C] |
| clay | 1 | 0.7 [C] | 0.5 [C] |
| clay | 1.5 | 0.5 [C] | 0.8 [C] |
| clay | 2 | 0.2 | 1.2 |
| clay-wholeframe | 0.5 | 0.1 [C] | 0.2 [C] |
| clay-wholeframe | 1 | 1.4 [C] | 0.5 [C] |
| clay-wholeframe | 1.5 | 0.5 [C] | 0.5 [C] |
| clay-wholeframe | 2 | 0.1 | 0.6 |
| green | 0.5 | 1.0 [C] | 0.7 [C] |
| green | 1 | 0.3 [C] | abst [C] |
| green | 1.5 | 0.7 [BC] | 0.5 [BC] |
| green | 2 | 0.7 [C] | 0.5 [C] |
| res720 | 1 | 0.5 [R] | 0.2 [R] |
| res540 | 1 | 0.9 [R] | 0.6 [R] |
| blur | 0.5 | 0.0 | 0.0 |
| blur | 1 | 0.0 | 0.0 |
| blur | 1.5 | 0.0 | 0.0 |
| blur | 2 | 0.0 | 0.0 |
| creep | 0.5 | 2.8 | 1.7 |
| creep | 1 | 5.4 | 2.8 |
| creep | 1.5 | 5.6 | 5.0 |
| creep | 2 | 7.2 L | 5.8 L |
| rotcrop | 0.5 | 0.4 | 0.3 |
| rotcrop | 1 | 0.6 | abst |
| rotcrop | 1.5 | 1.0 | 1.0 |
| rotcrop | 2 | 1.8 | abst |
| fisheye | 0.5 | 18.2 L | 18.8 L |
| fisheye | 1 | 32.2 L | 74.0 L |
| fisheye | 1.5 | 102.2 L | 117.0 L |
| fisheye | 2 | 161.6 L | 123.9 L |
| res360 | 1 | 0.9 P [R] | 1.1 P [R] |

What it shows:

* **Darkness stops calibration, and now says why.** The line finder needs line pixels of
  at least 110 brightness (`CourtConfig.line_min_brightness`); at night severity 1 the
  lines peak near 80 and every window abstains. Before this change the reason was only "No
  straight painted lines were found", followed by the pipeline's "Re-aim the camera" - wrong
  advice for a well-aimed camera at night. The reason now names the darkness and says
  re-aiming will not help (the pipeline's generic re-aim sentence still follows it; trimming
  that is a `pipeline._calibration` wording change left to the owner). Dusk (court brightness 55) still calibrates and is flagged
  darker; the retraining check flags darkness from about half the reference brightness.
* **Colour and resolution do not hurt calibration** (errors stay at or under ~1.5 px);
  the conditions check flags every colour change and every resolution below 1080p.
  360p rates the setup "poor" (score 45), 540p "fair" (54), 720p "fair" (59).
* **A wide-angle lens was invisible to the old fit check.** Barrel k1 = 0.06 already puts
  the near corners 18 px out, k1 = 0.12 32-74 px, while the residual stayed under 1 px,
  the setup score unchanged at 67 and no warning. The new per-line check flags all of
  them (bow 4.8-5.9 px at k1 = 0.06 against at most 1.9 px undistorted at any
  resolution, far lines excluded).
* **Framing is fragile in window B**: 2 degrees of roll plus 8% zoom abstains at two of
  four severities ("only 2 lines confirmed", "two placements fit equally well") while
  window A calibrates at all of them. Abstaining is the right behaviour; that it flips
  with severity says how close to the edge this framing is.

### 2. Tracking, window A (5258-5298 s)

"vs" is the baseline each row is compared with; "found" pairs shots within 0.5 s, "timed"
within 0.15 s; "court err" is the largest keypoint error at the clip's start / end, px
@1080p (the end uses the last chunk's own calibration); "UND" counts UNDETERMINED notes.

| variant | vs | staged | court err start/end (px @1080p) | setup | found rec / prec (0.5s) | timed rec (0.15s) | near rec | far rec | serves | points 1:1 | vs export rec | warnings fired | UNDETERMINED | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | original | yes | 0.0/0.0 | 67 fair | 16/16 100% / 16/16 100% | 16/16 100% | 8/8 100% | 8/8 100% | 2/2 100% | 1/1 100% | 11/12 92% | - | 3 | held |
| identity | original | yes | 0.3/0.3 | 67 fair | 12/16 75% / 12/12 100% | 7/16 44% | 6/8 75% | 6/8 75% | 1/2 50% | 1/1 100% | 8/12 67% | - | 3 | silent |
| dusk | identity | yes | 0.9/0.9 | 63 fair | 7/12 58% / 7/8 88% | 7/12 58% | 5/6 83% | 2/6 33% | 0/1 0% | 1/1 100% | 5/12 42% | conditions_dark, weak_ball | 3 | degraded-said |
| night | identity | NO | -/- | - | - / - | - | - | - | - | - | - | calibration_abstained | 0 | degraded-said |
| night-marked | identity | yes | 0.0/0.0 | 62 fair | 1/12 8% / 1/2 50% | 0/12 0% | 0/6 0% | 1/6 17% | 0/1 0% | 1/1 100% | 0/12 0% | conditions_dark, weak_ball | 3 | degraded-said |
| clay | identity | yes | 1.0/1.0 | 66 fair | 6/12 50% / 6/7 86% | 4/12 33% | 4/6 67% | 2/6 33% | 0/1 0% | 0/1 0% | 2/12 17% | conditions_colour, weak_ball | 3 | degraded-said |
| clay-wholeframe | identity | yes | 1.4/1.4 | 66 fair | 0/12 0% / 0/0 | 0/12 0% | 0/6 0% | 0/6 0% | 0/1 0% | 0/1 0% | 0/12 0% | conditions_colour | 1 | degraded-said |
| green | identity | yes | 0.5/0.5 | 66 fair | 7/12 58% / 7/7 100% | 7/12 58% | 5/6 83% | 2/6 33% | 0/1 0% | 0/1 0% | 5/12 42% | conditions_colour, weak_ball | 1 | degraded-said |
| res720 | identity | yes | 0.9/0.9 | 59 fair | 12/12 100% / 12/12 100% | 9/12 75% | 6/6 100% | 6/6 100% | 1/1 100% | 1/1 100% | 8/12 67% | conditions_resolution, weak_ball | 3 | held |
| res540 | identity | yes | 0.6/0.6 | 54 fair | 6/12 50% / 6/6 100% | 5/12 42% | 4/6 67% | 2/6 33% | 0/1 0% | 0/1 0% | 4/12 33% | conditions_resolution, weak_ball | 1 | degraded-said |
| fps30 | identity | yes | 0.1/0.1 | 67 fair | 9/12 75% / 9/11 82% | 7/12 58% | 4/6 67% | 5/6 83% | 1/1 100% | 0/1 0% | 7/12 58% | conditions_frame_rate | 4 | degraded-said |
| drops | identity | yes | 0.1/0.1 | 67 fair | 11/12 92% / 11/14 79% | 9/12 75% | 5/6 83% | 6/6 100% | 1/1 100% | 1/1 100% | 7/12 58% | frame_drops | 3 | degraded-said |
| blur | identity | yes | 0.3/0.3 | 67 fair | 1/12 8% / 1/1 100% | 1/12 8% | 1/6 17% | 0/6 0% | 0/1 0% | 0/1 0% | 0/12 0% | weak_ball | 1 | degraded-said |
| crf38 | identity | yes | 1.1/1.1 | 67 fair | 8/12 67% / 8/8 100% | 7/12 58% | 5/6 83% | 3/6 50% | 0/1 0% | 1/1 100% | 5/12 42% | weak_ball | 3 | degraded-said |
| creep | identity | yes | 4.4/40.3 | 66 fair | 10/12 83% / 10/11 91% | 9/12 75% | 6/6 100% | 4/6 67% | 0/1 0% | 0/1 0% | 6/12 50% | weak_ball | 2 | missing-warning |
| creep-chunked | identity | yes | 4.4/8.5 | 66 fair | 11/12 92% / 11/12 92% | 11/12 92% | 6/6 100% | 5/6 83% | 1/1 100% | 1/1 100% | 6/12 50% | drift, loose_fit | 3 | degraded-said |
| rotcrop | identity | yes | 0.7/0.7 | 68 fair | 12/12 100% / 12/13 92% | 10/12 83% | 6/6 100% | 6/6 100% | 1/1 100% | 1/1 100% | 9/12 75% | - | 3 | held |
| fisheye | identity | yes | 32.3/32.3 | 67 fair | 11/12 92% / 11/11 100% | 9/12 75% | 6/6 100% | 5/6 83% | 1/1 100% | 1/1 100% | 7/12 58% | loose_fit | 3 | degraded-said |
| noaudio | identity | yes | 0.3/0.3 | 67 fair | 12/12 100% / 12/12 100% | 12/12 100% | 6/6 100% | 6/6 100% | 1/1 100% | 1/1 100% | 8/12 67% | no_audio | 3 | held |

### 3. Tracking, window B (450-500 s)

| variant | vs | staged | court err start/end (px @1080p) | setup | found rec / prec (0.5s) | timed rec (0.15s) | near rec | far rec | serves | points 1:1 | vs export rec | warnings fired | UNDETERMINED | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | original | yes | 0.0/0.0 | 67 fair | 17/17 100% / 17/17 100% | 17/17 100% | 10/10 100% | 7/7 100% | 3/3 100% | 2/2 100% | 15/17 88% | - | 2 | held |
| identity | original | yes | 0.1/0.1 | 67 fair | 16/17 94% / 16/17 94% | 16/17 94% | 10/10 100% | 6/7 86% | 3/3 100% | 2/2 100% | 14/17 82% | - | 2 | held |
| clay | identity | yes | 0.5/0.5 | 66 fair | 11/17 65% / 11/13 85% | 10/17 59% | 7/10 70% | 4/7 57% | 3/3 100% | 2/2 100% | 7/17 41% | conditions_colour, weak_ball | 2 | degraded-said |
| res540 | identity | yes | 0.6/0.6 | 54 fair | 14/17 82% / 14/15 93% | 13/17 76% | 10/10 100% | 4/7 57% | 3/3 100% | 2/2 100% | 13/17 76% | conditions_resolution, weak_ball | 2 | degraded-said |
| fps30 | identity | yes | 0.1/0.1 | 67 fair | 17/17 100% / 17/18 94% | 14/17 82% | 10/10 100% | 7/7 100% | 3/3 100% | 2/2 100% | 13/17 76% | conditions_frame_rate | 2 | held |
| drops | identity | yes | 0.1/0.1 | 66 fair | 16/17 94% / 16/17 94% | 14/17 82% | 10/10 100% | 6/7 86% | 3/3 100% | 2/2 100% | 13/17 76% | frame_drops | 2 | held |
| creep-chunked | identity | yes | 3.9/12.6 | 66 fair | 14/17 82% / 14/16 88% | 12/17 71% | 9/10 90% | 5/7 71% | 3/3 100% | 2/2 100% | 10/17 59% | drift, weak_ball | 2 | degraded-said |
| fisheye | identity | yes | 68.3/68.3 | 67 fair | 15/17 88% / 15/15 100% | 15/17 88% | 10/10 100% | 5/7 71% | 3/3 100% | 2/2 100% | 13/17 76% | loose_fit | 2 | degraded-said |
| noaudio | identity | yes | 0.1/0.1 | 67 fair | 17/17 100% / 17/17 100% | 17/17 100% | 10/10 100% | 7/7 100% | 3/3 100% | 2/2 100% | 14/17 82% | no_audio | 2 | held |

### 4. Did the tracker say so?

| Perturbation | What degraded | What the tracker said | Verdict |
|---|---|---|---|
| Bench re-encode (`identity`) | A: 4 of 16 shots lost (incl. the far serve fault), 9 of 16 re-timed by 0.15-0.46 s; B: 1 of 17 | nothing | **silent** (open, see below) |
| Dusk | A: shots 58%, far end 2/6, serve missed | darker than tuning; ball tracking weak | said |
| Night | calibration impossible | abstained, and now names darkness as the cause | said (fixed) |
| Night, court marked by hand | 1 of 12 shots | darker than tuning; ball tracking weak | said |
| Clay court (ball kept yellow) | A 50%, B 65%; far end worst | unfamiliar court colour; ball tracking weak | said |
| Clay, whole frame (ball turned blue) | 0 shots | colour flagged; used to add "**ball tracking held up**" | said (false claim fixed) |
| Green court | A 58%, no point found | colour flagged; no point found | said (fixed) |
| 720p | held | lower resolution flagged | held, said |
| 540p | A 50% (serve missed, no point), B far end 4/7 | used to say nothing; now lower resolution + no point found | said (fixed) |
| 30 fps | A: serve missed, one rally split into two points; B held | used to say nothing; now lower frame rate | said (fixed) |
| Dropped frames (VFR) | held | gaps inside points named | held, said |
| Motion blur | 1 of 12 shots, whole rally set aside as warm-up | used to say only "1 hit excluded"; now "no point found although hits were" | said (fixed) |
| CRF 38 compression | A 67%, far end 3/6 | ball tracking weak | said |
| Creep, one 150 s chunk | court 40 px off by the clip's end; serve missed | no point found - but **nothing about the moved camera** | **missing drift warning** (open) |
| Creep, 15 s chunks | court followed (8.5 px A / 12.6 px B at the end) | court moved, re-calibrated twice | said |
| Roll + crop | held | nothing (nothing needed) | held |
| Wide-angle lens | court 32 px (A) / 68 px (B) off near the corners; shots held | used to say nothing; now "painted lines curve away" | said (fixed) |
| No sound | held (audio confirmed 4 hits but changed none here) | used to say nothing; now "no sound the tracker could read" | said (fixed) |

## Silent degradations found

### Fixed here (each with tests)

1. **Audio silently dropped for any file whose clock does not start at 0**
   (`events.read_audio_onsets`). ffmpeg adds the container's start offset to `-ss`; the
   video reader already took it off, the audio reader did not. A clip cut with its times
   kept (start 5270 s) was read from 10540 s - past its end - so the run had no sound
   and said nothing. On the reference recording (start 0.017 s) onsets were 17 ms early.
2. **Night footage told to "re-aim the camera"** (`court.detect_court`). When no pixel is
   bright enough to be a line, the abstention now says the picture is too dark, with the
   number, and that re-aiming will not help.
3. **Wide-angle lens distortion invisible** (`calibrate.line_bow_px`, new
   `CalibrationQuality.line_bow_px`, `CalibrationConfig.max_line_bow_px = 4.0`). The fit
   residual cannot see it: the line finder fits straight lines to bowed ones and their
   crossings agree with a homography. Each found near-side line is now scored by the 90th
   percentile of its distance from the painted pixels; over 4 px adds a calibration warning
   and a setup-advice consequence naming a wide-angle lens or a camera that moved while
   the court was measured.
4. **"Ball tracking held up" said when nothing was tracked** (`pipeline.retraining_advice`).
   With no rally found, coverage was measured over zero frames and passed. It now says
   it could not be checked; `track_match.py` no longer prints "ball tracking was not
   weak" in that case.
5. **Lower resolution and frame rate not flagged** (`conditions.compare`, new
   `RetrainingConfig.min_height_ratio = 0.75` and `min_fps_ratio = 0.75`; the reference
   JSON gains `"nominal_fps": 60.0`, and `measure_conditions.py` records it for future
   references). At 960x540 the far ball is ~1.3 px, under `BallConfig.min_blob_px = 2`.
6. **A whole rally set aside as warm-up with no warning** (`pipeline.no_point_notes`).
   When hits are found but not one point, a note now says every serve was missed.
7. **No note when the recording has no readable sound** (`pipeline._stage`).

Bench-side bugs found and fixed along the way: `add_noise` truncated instead of rounding
(darkened every noisy frame by half a level), and the first clay variant rotated every
hue, turning the yellow ball blue (kept as `clay-wholeframe`, since it measures how much
the detector leans on ball colour - entirely).

### Open, for the owner

1. **Camera movement inside a chunk is never noticed.** Drift is checked only at chunk
   starts (`PipelineConfig.chunk_seconds = 150`), so any run of up to 150 s - and the first
   150 s of every match - never checks it, and a bump mid-chunk is caught only at the next
   chunk start. The single-chunk creep clip ended 40 px off with no drift note. Suggested:
   also check alignment at each chunk's *end* (and mid-chunk for long chunks), reusing
   `_judge_alignment`; that is a pipeline change, so not made here.
2. **Results move with a visually lossless re-encode.** Re-encoding the same clip once
   (H.264 CRF 18, same resolution, VFR gaps filled to 60 fps) lost 4 of 16 shots in A -
   including the far serve fault - and re-timed 9 of 16 by up to 0.46 s; B lost 1 of 17.
   Hit timing comes from kinks in the ball track, which small pixel changes move. Anything
   that transcodes a recording (messaging apps, some uploads) changes the tracker's output,
   and agreement at 0.15 s is a fragile measure of it. This is a stability property of the
   motion detector, not a missing note - a learned ball model (Track B) is the likely fix.
3. **The motion ball detector depends on the ball's colour entirely.** With the ball blue
   it found nothing. Pink, orange or worn balls are untested; the conditions check
   measures the court only.
4. **Far end and serves are where every degradation lands first.** Across variants the far
   end lost shots before the near end, and the serve (a short, fast flight) was the first
   shot lost at 540p, 30 fps, dusk, clay, green, blur and CRF 38 - which then takes the
   whole point with it (set aside as warm-up). A point whose serve was missed but whose
   rally was tracked could be kept with an inferred serve (the tracker already infers
   serve rows when a return is seen); worth looking at in `segment`.
5. **30 fps splits rallies** into extra points (A: one rally became two, with an extra
   UNDETERMINED game note). The frame-rate note now warns, but segmentation's timing
   gaps (`SegmentConfig`) were tuned at 60 fps.
6. **Severity cliff under darkness.** Between dusk (calibrates, 58% of shots) and night
   (cannot calibrate) there is no graceful middle; with keypoints marked by hand the night
   clip kept 1 shot in 12. Night play needs a ball model trained on night footage, not a
   threshold change.
7. **The `--restage` path cannot follow a renamed file** (checksummed work folder), and the
   bench's calibration error for a re-calibrating run needs the chunk checkpoints, since the
   staged match stores only the first calibration (`tracking.calibration`). Worth storing
   the per-chunk calibrations in the staged block.

## Limits of this bench

* One recording, two 40-50 s windows, 12-17 shots each: enough to see halvings, not to
  rank small effects. Wall times are unreliable (the machine was shared with other jobs);
  peak memory per run was 530-790 MB.
* Simulated conditions are approximations: darkness as gain/gamma/noise (a real night
  sensor also blurs and changes white balance), court colour as a hue rotation (real clay
  has different texture and line contrast), lens distortion as a one-parameter radial
  model, shake as smooth sine waves.
* Compression and the bench's own re-encode interact with every pixel perturbation; the
  `identity` baseline cancels the bench's effect on average but not run to run (see open
  item 2).
* Runs used `--no-pose` and the motion ball detector; pose-based strokes and the learned
  ball model were not tested.
* Some runs were re-staged (`run --restage`) after the note fixes, so their notes are
  current while their tracking is as first run. `clay-wholeframe` could not be re-staged
  (its clip was renamed) and keeps its pre-fix note; the `green` run shows the fixed one.
  The A `creep-chunked` run was tracked before the far lines were excluded from the bow
  check, so its `loose_fit` is the old false alarm from a moving camera.
* Not covered: indoor courts, shadows, doubles, occlusion by people walking past, corrupted
  files and very long recordings.

## What should be documented (README / CLAUDE.md, not edited here)

* `scripts/robustness_bench.py`, `tracking.perturb`, `tracking.robustness` and this
  document belong in the "Independent tracker" section and Project Structure.
* The new warnings: lens / moved-camera bow (`line_bow_px`), darkness reason on
  abstention, resolution and frame-rate conditions, "no point found", "no sound".
* The audio start-offset fix (it changes onset times by one frame on the reference
  recording).
* `docs/capture-protocol.md` for collecting real-condition footage.

