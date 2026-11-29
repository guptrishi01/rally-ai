# Ball model (Track B): training, evaluation, and when to retrain

This covers how the independent tracker's accuracy is measured, how to build a
training set for the learned ball detector (Track B) from your own matches, how to
train it on a cloud GPU, how to pin the result, and how the "retraining suggested"
note decides when your footage is unlike anything the detector was tuned on.

**Nothing here trains on this machine.** It is CPU-only and short of memory
(spec section 12, decision 4). Training runs in a separate cloud-GPU session. Only
inference runs here. Weights never go in the repository.

---

## 1. Measuring accuracy: `scripts/eval_tracker.py`

```
python scripts/eval_tracker.py <pending.json> --reference export.xlsx --clock-offset 1.99 \
    [--start 355 --end 600] [--json results.json]
python scripts/eval_tracker.py <pending.json>        # confirmations only
```

It scores a match staged by `scripts/track_match.py` (a whole match or a
`--start/--end` stretch) against two references (`tracking/evaluate.py`):

* **A SwingVision export of the same match.** This is a *weak* reference.
  SwingVision has its own errors and recording gaps, so results are reported as
  agreement, never as accuracy. The script reports:
  * shot recall and precision, with recall split by court end;
  * hitter end;
  * stroke family, with the tracker's abstentions ("Unclear") counted separately;
  * shot role;
  * serve recall;
  * server end;
  * whether the server won each point;
  * bounce distance error (median, p90, mean), overall and by landing half;
  * speed difference (signed and absolute);
  * a **confidence calibration table**: for each band of hit confidence, how many
    of the tracker's shots paired with a reference shot.

  Every figure is printed as `hits/total (pct)`, and an empty measure prints
  `0/0 (n/a)`. Shots pair by time, closest first and one-to-one, within
  `--tolerance` (0.15 s; serves use 0.3 s). Without `--clock-offset`, the offset is
  estimated by pairing as many shots as possible, and the output says it was
  estimated.
* **The reviewer's own confirmations (the correction loop).** When you confirm a
  tracked point in the review modal, the confirmed outcome is a human judgement.
  The tracker's original guess can still be rebuilt from the shot rows staged with
  the match, so every confirmed point becomes a free labelled example of "who won"
  and "how it ended". This needs no new storage and no schema change.

---

## 2. The "retraining suggested" note

`pipeline.retraining_advice` asks two separate questions. Both are measured against
`src/tracking/models/ball_conditions_reference.json`.

### The reference (measured 2026-11-25, not guessed)

| | value |
|---|---|
| footage | `full_match_video (1).mp4`, SHA-256 `1ee15140b480...dbbd91`, 5741.9 s, 1920x1080 |
| sampling | 288 single frames, one every 20 s from 0 to 5740 s. One seek per frame (about 0.5 s each), so roughly 2.5 minutes in all. Only the court surface (the near half, through the calibration) is measured. |
| court brightness | min 99.3, p5 105.8, median 114.6, p95 119.7, max 123.5, std 4.4 |
| court colour | mean RGB (82.5, 118.7, 169.4); chromaticity distance of single frames from the mean: median 0.017, max 0.062, std 0.0125 |
| ball tracking | rally coverage 0.878, mean confidence 0.435 (Phase 6 chunks over 355-502 s, 7 SwingVision points, 3164 rally frames) |

The old hard-coded values were brightness 120 and RGB (70, 110, 140). Both were
wrong: the real court is about RGB (83, 119, 169).

### Question 1: does the footage look unlike the reference?

A run counts as "outside the reference" in either of these cases:

* Its court brightness lies **beyond the whole match's range** (99-124) by more than
  `max(3 x std, 25% of the median)`. That works out to below **70** or above
  **152**.
* Its **chromaticity** (each channel's share of R+G+B) is further from the
  reference mean than any reference frame was, by more than
  `max(3 x std, 0.03)`. That is a distance above **0.0995**.

How each part was derived:

* The 3-sigma margin is measured. It is the normal variation within one match
  (clouds, shadows, players crossing the court).
* The floors (25%, 0.03) are **a judgement**. No footage in other conditions exists
  yet, so nothing shows where the detector actually starts to fail.
* Chromaticity is used so that a darker picture of the same court registers as a
  brightness difference only, never as a colour difference too.

What these limits would catch:

* The dim limit, 70, is 61% of the reference's median brightness. Footage darker
  than that (for example dim floodlights or dusk) is flagged; brighter night play
  passes.
* A clay court (chromaticity about (0.45, 0.33, 0.22)) is flagged at a distance of
  about 0.33.
* A green court is flagged at about 0.26.

### Question 2: was the ball tracked worse than on the reference?

Ball tracking counts as weak if either of these holds:

* Rally coverage is below 0.6 x 0.878 = **0.53**.
* Mean confidence is below 0.6 x 0.435 = **0.26**.

Two further rules carry over from earlier phases unchanged: more than half the
points weak, or more than 60% of shots with no result. The 0.6 factor is a judgement.

If the reference had no tracking baseline, the old absolute floors would apply and
the note would say they are provisional.

### Where the note appears

The note is informational and never blocks anything. It appears in:

* the import notes;
* the review modal's "Ball model" panel;
* the CLI's `Retraining suggested (informational): ...` line.

It names the reason in plain words, for example: "footage much darker than the
conditions the ball detector was tuned on: court brightness 45 against 99-124 on the
reference recording (39% of its median) - night, dusk or heavy shade".

### Updating the reference after a retrain

Run these over every recording in the new training set:

```
python scripts/measure_conditions.py sample <video> samples.jsonl --calibration cal.json \
    --start 0 --end 1500 --every 20        # repeat in short ranges
python scripts/measure_conditions.py build samples.jsonl <video> \
    --detector ball-heatmap-v1 --tracking-baseline baseline.json
```

`--detector` names the registry entry the reference describes, so the note always
describes the model actually in use.

---

## 3. Camera setup score

`calibrate.setup_advice` turns the calibration's numbers into a rating and plain
consequences. It appears as an import note, as the "Camera setup" panel in review,
and in the CLI output.

On the reference recording:

* The setup score is 66/100, rated "fair" (bands: 75 or more is good, 50-75 fair,
  below 50 poor).
* One pixel at the far baseline covers 0.28 m of depth, about 20 times the near
  end's 0.014 m.
* The far baseline is hidden behind the net tape.

So the advice is that filming from higher up, further back and centred would help
most.

---

## 4. Robustness: what was measured

### Camera drift

The court was re-calibrated at 9 moments across the match. Each calibration was
compared with the run's first calibration, which was made at 355 s. As a noise
floor, a second calibration was made 20 s after each one.

* **Noise floor:** the paired calibrations differed by **0.7-3.4 px** (median
  1.9 px).
* **Real movement:** the camera crept away from its first position by
  **4.9-6.5 px** after about 1600 s, consistently.

Each calibration was then laid over an independent median frame 40-50 s later, and
the mean distance from its lines to the painted lines (`line_alignment_px`) was
measured:

* the first calibration: **0.66 px** on average (t >= 1200 s, 8 moments);
* the fresh calibration: **0.35 px**;
* the fresh one was better at 7 of the 8 moments (all except t = 4400 s).

Per-chunk re-calibration therefore measurably helps, and it is cheap because the
drift check already re-calibrates every chunk.

`PipelineConfig.recalibrate` (default on) adopts a fresh calibration only when both
of these hold:

* the court has moved more than `recalibrate_px = 4` px (above the noise floor);
* the fresh fit lies closer to the painted lines on 5 frames from the middle of the
  chunk.

An unjudgeable or worse fit is never adopted, and the note says which happened.

### Frame drops (VFR)

Gaps longer than the ball track bridges are listed in the staged match, along with
the points they fall inside. A gap counts when it is longer than 0.1 s and also
longer than twice the usual frame interval.

### Damaged or cut-short files

* Frames the timestamp index lists but decoding never produced are reported as
  holes, with times and counts. A chunk's shortfall is measured, never assumed.
* A file whose frames stop more than 2 s before its header's duration is reported
  as cut short.
* A file ffmpeg cannot open at all is refused with ffmpeg's reason (from Phase 2).

### Dead-time pre-pass (`--skip-dead-time`, off by default)

The pre-pass listens to the whole recording's audio (5.7 s for 95 minutes) and skips
stretches of 10 s or more with no burst of ball-strike sounds.

Results on the reference match:

* It skips **893 s of 5742 s (15.6%)** in 37 stretches.
* **0 of 683** SwingVision shots and **0 of 176** points fall in a skipped stretch.
* The closest shot to a skipped stretch is **0.41 s** from its edge.

Caveats:

* With 4 s of padding instead of 5, one shot would be lost.
* The settings were chosen on this same recording.
* The audio here is noisy: neighbouring courts are audible. That keeps many quiet
  stretches active, which is why the saving is modest.
* Skipped frames are still decoded (only tracking is skipped). Tracking is about
  5 s of CPU per video second against about 0.4 s to decode, so the expected saving
  is roughly 14% of tracking time. This was estimated, not timed: a whole-match run
  was not affordable on this machine.

Two alternatives were tried and rejected:

* **Keyframe-only motion:** the recording has a keyframe only about every 59 s.
* **Low-resolution motion over the court:** warm-up and walking between points
  overlap play too much to separate.

---

## 5. Building a training set

```
python scripts/export_ball_dataset.py <pending.json> D:/ball-data/match-2026-08-21 \
    --split train [--min-confidence 0.4] [--frames labelled|all|none] [--confirmed-only]
```

The export:

* reads the run's checkpoints, which are kept by default, to get the ball's
  per-frame track;
* writes one clip per tracked point;
* writes `labels.csv` and `manifest.json`, with the source video's SHA-256, the
  detector, the split and the counts by label source;
* writes JPEG frames.

Keep the output **outside the repository**: it is your own footage.

`labels.csv` columns: `clip, frame, pts, file, visibility, x, y, label_source,
confidence, point_number, confirmed_point, split`.

* `visibility` is 1 (position given), 0 (a person said the ball is not in the frame)
  or -1 (unknown).
* `label_source` is one of:
  * `human`;
  * `tracker-measured`: a pseudo-label from the classic detector, at or above
    `--min-confidence`;
  * `tracker-bridged`: excluded from training by default;
  * `unlabelled`: **never** to be treated as "no ball".

This is the same idea as TrackNet's per-frame label CSV (visibility, x, y), and it is
easy to convert.

### Corrections

1. Open `labels.csv` in a labelling tool (CVAT, Label Studio, or a spreadsheet next
   to the frames).
2. Fix or confirm positions, and set `label_source=human` on every row you checked.
3. Re-export with `--corrections fixed.csv`. Human rows replace tracker rows, and
   frames you added are kept.

Start with points you confirmed in review (`--confirmed-only`, or
`confirmed_point = 1`).

### Splits

Use one split per **match**, never per frame: adjacent frames leak between splits.
Keep at least one whole match, ideally at another venue or time of day, as `test`.

---

## 6. Training on a cloud GPU (Colab or Kaggle)

1. Upload the dataset folders (labels, manifest, frames) to the notebook's storage.
2. Train a TrackNet-family model. Its input is three consecutive frames, resized
   (for example to 512x288). Its target is a Gaussian heatmap at (x, y) for
   `visibility == 1` rows. Rows with `visibility == -1` get no loss.
   * The code may be AGPL or another open licence (spec section 12, decision 1).
   * Public non-commercial tennis datasets may be mixed in to bootstrap (decision 3),
     but evaluate on **your own** held-out match.
3. Evaluate on the `test` match:
   * localisation error (median and p90, in pixels);
   * detection recall and precision at a 4 px tolerance;
   * results by visibility.

   Then run `scripts/eval_tracker.py` on a match tracked with the new model and
   compare with the classic detector's numbers.
4. **Export for CPU inference as TorchScript**, with preprocessing inside the module.
   The module must take a `(3, H, W, 3)` uint8 tensor (the frames as the tracker
   holds them) and return an `(H, W)` float heatmap in 0..1 at the input resolution.
   This keeps resizing and normalisation pinned to the weights:

   ```python
   class Exported(torch.nn.Module):
       def __init__(self, net): super().__init__(); self.net = net
       def forward(self, frames):                      # (3, H, W, 3) uint8
           x = frames.permute(0, 3, 1, 2).float() / 255.0
           h, w = x.shape[-2:]
           x = torch.nn.functional.interpolate(x, size=(288, 512), mode="bilinear")
           heat = self.net(x.reshape(1, 9, 288, 512))[0, 0].sigmoid()
           return torch.nn.functional.interpolate(heat[None, None], size=(h, w))[0, 0]
   torch.jit.script(Exported(model).eval()).save("ball-heatmap-v1.pt")
   ```
5. Download the `.pt` file. Do not commit it.

## 7. Pinning the weights

1. Copy the file into the weights folder, outside the repo
   (`%LOCALAPPDATA%/rally-ai/models` on Windows; see `models.default_weights_dir`).
2. Hash it:
   `python -c "from tracking import models; print(models.weights_checksum('<path>'))"`.
3. Add or replace the registry entry in `src/tracking/models/__init__.py`:

   ```python
   BALL_HEATMAP = ModelSpec(
       name="ball-heatmap-v1", task="ball_heatmap", backend="torch",
       weights="ball-heatmap-v1.pt", release="first-party 2026-12-01 (Colab, 3 matches)",
       licence="first-party", sha256="<the hex digest>",
   )
   ```

   Then set `ModelConfig.ball_model` to its name.
4. `models.load_ball_heatmap(config)` checks that the file exists and that its
   SHA-256 matches. It refuses an unpinned or different file, loads it with
   `torch.jit.load(map_location="cpu")`, and returns a `ball.HeatmapModel` whose
   provenance source is `name@release`. It also checks, once, that running a
   region through the module's own network (`TorchScriptHeatmap.predict_region`,
   needed for crops) reproduces the pinned wrapper; a module that does not is
   refused. The CLI wires it up: `scripts/track_match.py ... --ball-detector
   learned|hybrid [--ball-region frame|far] [--ball-stride N]` (section 9).
5. Re-measure the conditions reference over the new training recordings, with
   `--detector ball-heatmap-v1` (section 2), and record the new tracking baseline.

## 8. How the retraining flag ties in

* The reference file records which detector it describes and which footage it was
  measured on.
* When a tracked match's lighting or court colour falls outside that footage's range,
  or its ball coverage falls well below that footage's, the note says so and names
  the reason.
* Those matches are the ones to export (section 5), label, and add to the next
  training run, as a held-out `test` match first.
* After the retrain, update the reference (section 2), so the next note is judged
  against the conditions the new model has actually seen.

## 9. Running it on a CPU, and what it measured (ball-heatmap-v1, 2026-11-27)

`ball-heatmap-v1` is pinned and loads. It is **opt-in**, and so is everything
below: on the held-out stretch it did not beat the classic detector at the shot
level, and on this laptop it cannot run a whole match in the time the classic
detector does.

### How it can be run (`HeatmapConfig`, `scripts/track_match.py`)

* `--ball-detector learned`: the model alone. Frames are first reduced to 512x288
  with area averaging - which is what the training frames went through; the
  exported wrapper's own resize is bilinear without antialiasing, so feeding it
  full-size frames also differed from training - and the pinned module's resize
  is then the identity.
* `--ball-detector hybrid`: the classic detector on every frame, plus the model
  where `--ball-region` says (`far` by default). A learned and a classic candidate
  closer than `merge_px` are one candidate: the learned position, the higher score
  and the classic blob's size.
* `--ball-region far`: the model runs only on the part of the reduced frame where a
  ball over the far half, up to `region_height_m` (6 m), can be - 136x288 of the
  288x512 frame on the reference camera. The region is run through the module's
  own network (`predict_region`); the loader checks once that this reproduces
  the pinned wrapper.
* `--ball-stride N`: with nothing found recently the model runs on every Nth frame;
  each probe looks `N - 1` frames ahead, so once it finds something the frames
  since the last probe are still scored, and every frame is scored for
  `dense_seconds` after any find.
* **Learned candidates claim no size.** A heatmap's spread is not the ball's blob,
  and the events stage rejects a hit whose ball "looks the wrong size" for the
  player's distance. The first hybrid run passed the heatmap spread as the size
  and found 15 hits instead of 38; it is now `extent = 0` (observation `extent`
  None), and only a classic blob's size is ever used.
* Every setting is written into the detector's provenance name, e.g.
  `motion-ball-v1+ball-heatmap-v1@... [512x288 far(6m) stride 4 dense 0.5s]`, so the
  checkpoint fingerprint changes with it and resuming under other settings is
  refused (`tests/tracking/test_pipeline.py`).

### Speed (i7-1165G7, 4 threads; the machine was shared and loaded throughout)

| Variant | s/frame |
|---|---|
| Pinned wrapper, full 1080p frames in (before) | 0.38-0.55 quiet, ~1.0-1.2 loaded |
| Reduced to 512x288 first, whole frame | about the same: the network, not the resize, is the cost |
| Far region 6 m (136x288) | 0.33-0.45 loaded (0.43 averaged over 10,079 frames) |
| Far region 3 m (80x288) | 0.29-0.35 loaded |
| onnxruntime, same network, 288x512 / 136x288 / 80x288 | 0.22-0.53 / 0.08-0.16 / 0.05-0.09 |
| torch dynamic int8 | no effect: it quantises Linear layers, and this network is all Conv2d |
| onnxruntime static int8 (random calibration, speed only) | no faster than fp32 |
| torch bf16 autocast | 2-3x slower (no bf16 hardware) |
| torch `optimize_for_inference`, channels-last | within the noise |

The stride schedule, replayed on the model's real answers over 5241-5409 s: it
finds something in 27% of frames, so it runs on 100% / 69% / 55% / 47% of frames
at stride 1 / 2 / 4 / 8, keeping 98-99% of the frames with a find. The finds
cluster where play is, so a stride saves about half during rallies, not more.

**Projection.** The classic run of the whole match took 5.3 h (220 s per video
minute, dead-time pre-pass on, pose on). Adding the far-region model at stride 4
costs about 289,000 tracked frames x 0.55 x 0.33-0.43 s = **15-19 h more** in
torch, or about 5 h more with onnxruntime at the 6 m region. **No variant measured
brings a whole match well under 8 h**; the closest (onnxruntime, 3 m region,
stride 4, about 3-4 h more) would still be 8-9 h, and it is not built because
the model did not earn it (below). onnxruntime is therefore **not** added as a
dependency.

### Quality, 5250-5400 s (held out from training), `--no-pose`

Against the SwingVision export (a weak reference, 29 shots: 14 far, 15 near),
clock offset 1.99 s. The learned answers were computed once per frame by the
production detector and replayed into otherwise identical runs; the region is
applied by peak centre.

| Run | recall | far recall | near recall | far precision | near precision |
|---|---|---|---|---|---|
| Classic | 24/29 | 9/14 | 15/15 | 9/17 | 15/21 |
| Classic + backward growth (no stop at players) | 21/29 | 8/14 | 13/15 | 8/17 | 13/21 |
| Classic + backward growth, stopping at players | 23/29 | 8/14 | 15/15 | 8/17 | 15/22 |
| Hybrid, far region 6 m, stride 1 | 21/29 | 8/14 | 13/15 | 8/19 | 13/20 |

* At the track level the hybrid is better: frames with a measured ball position
  in the far region rose from 1,805 to 2,676 (+48%), and where both detectors had
  the ball they agree to a median 1.9 px. The events stage, tuned on classic
  tracks, did not turn that into more far shots.
* The footage labels overlap this stretch at one point (5316.8 s); every run found
  it as one point with the right server.
* So **classic stays the default**: the hybrid does not improve far-end shots and
  costs two near-end shots.

### Two-direction linking (`BallConfig.extend_backward`, off)

`link_candidates` already smoothed each chosen path in both directions (a Kalman
filter forward, an RTS smoother back) and bridged silences up to `max_gap_seconds`
inside it; it grew paths forward only. `extend_backward` adds the backward half:
after paths are chosen, each grows backward from its own later motion, under the
same gate, speed limit and gap reach, over the frames since the previous chosen
path. It adds only detections (measured), never fills a silence longer than
`max_gap_seconds`, and is refused when the longer path fails `judge`. Measured
without a stop it cost three shots (table above): growing back past a hit joins
the shot before to the shot after and removes the break the events stage looks
for. `extend_stops_at_players` (default on) stops it at the first detection
inside a player's box. That recovered the near end (15/15) but still lost one far
shot and added one near false shot against plain classic, with far-region measured
frames barely changed (1,805 -> 1,821). So `extend_backward` stays **off**: it is
there to measure again once the events stage or the detector changes, not a win
today.

### What would change the answer

* **A cheaper network**: WASB-SBDT's small HRNet (~1.5M parameters, three frames in,
  three heatmaps out, MIT code; weights licence unchecked) would cost a fraction of
  this U-Net per frame and covers three frames a pass. Retraining is a Colab run of
  section 6 on the same exported data, about the same few GPU hours.
* **Labels that are not the classic tracker's**: v1 imitates the tracker it was
  meant to beat (2976/3129 within 10 px of tracker-made labels). Human-corrected far
  frames (section 5, Corrections) are what would let it beat it.
* **Events tuned on learned tracks**: the hybrid's extra far positions are there;
  hit and bounce thresholds were set on classic tracks.
* A finer far crop (the far ball is under a pixel at 512x288) would need a model
  trained at that scale; running v1 at 2x is outside what it was trained on, and was
  not measured.
