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
python scripts/measure_conditions.py crispness <video> samples.jsonl \
    --start 0 --end 5740 --bursts 96       # motion smear; without it no crispness spread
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

The corrected CSV must stay in the folder of the export it was made from: that
export's `manifest.json` is what says which recording (SHA-256) and split the rows
belong to. A `--corrections` CSV with no `manifest.json` beside it, an unreadable
one, or one naming another recording or another split is refused, and nothing is
written (2026-12-10).

Start with points you confirmed in review (`--confirmed-only`, or
`confirmed_point = 1`).

### Splits

Use one split per **match**, never per frame: adjacent frames leak between splits.
Keep at least one whole match, ideally at another venue or time of day, as `test`.

**The split guard fails closed.** A recording's split lives in the benchmark split
manifest (`splits.json` in `--labels-dir`), keyed by the video's SHA-256 and written
only by `scripts/register_split.py` (an entry never changes split). Today: 2026-08-21,
2026-12-01 and 2026-08-18 part 2 are **test**; 2026-08-18 part 1 is **train**. Every
training input is identified by SHA-256 and looked up there, never by a file name:

* `export_ball_dataset.py` - the recording itself (`benchmark.check_export_split`), a
  `--human-labels` file by the recording SHA-256 it names
  (`benchmark.check_label_file_split`; its own `split` field and its name are not
  trusted, and a label file naming no recording is refused), and a `--corrections`
  CSV by the export manifest beside it.
* `train_stroke_model.py` - the run's recording (`video_checksum` in the work folder's
  `manifest.json`) must be registered as train (`benchmark.check_recording_split`).
* The labelling tool's TrackNet CSV download (`/api/label/<file>/tracknet.csv`) - only
  for a recording the manifest holds in train or val.

There is no override flag. The labelling tool records a new, unregistered match only
as test; joining train or val is done with `register_split.py`.

**Label files are bound to their recording.** Staged names collide - 2026-08-18 part 1
(train) and part 2 (test) both stage as `2026-08-18_Elangovan_Shanmugam` - so a label
file is opened only when the recording SHA-256 it names (`match.video.sha256`) is the
staged match's own (`benchmark.open_labels`). When the plain
`<match>.labels.json` already belongs to another recording, the match gets its own
`<match>.<sha256[:12]>.labels.json` (and task file beside it). A label file that
names another recording is refused by the labelling tool, the review modal's
corrections, `ball_label_task.py make`/`make-test`/`score --pending`; a label file that
names no recording (an older one) is opened for labelling and scoring with a note, and
refused for training.

**The pinned stroke model was trained on a test recording.** `stroke-logreg-v1`
(`tracking.models.STROKE_LOGREG`) was fitted by `scripts/train_stroke_model.py` on the
2026-08-21 match before the stroke script had a split guard, and 2026-08-21 is a test
recording. The pinned file is unchanged; the script now refuses 2026-08-21, so the
model cannot be refitted on it, and any stroke agreement measured on 2026-08-21 with
that model is agreement on its own training match, not a held-out figure.

**Retrained 2026-12-11: `stroke-logreg-v2` is the default.** Fitted on 2026-08-18 part 1
only (the one train recording; 147 learnable shots: Serve 42, Forehand 61, Backhand 44;
abstain threshold 0.83 against v1's 0.69), pinned as `tracking.models.STROKE_LOGREG_V2`,
and named by `StrokeModelConfig.model` and `load_stroke_model`'s default. v1 stays loadable
by name (`load_stroke_model("stroke-logreg-v1")`); `track_match.py` has no flag for it yet.
On 2026-08-18 part 2 (test), agreement with the export's Stroke column (a weak reference):

| | v1 | v2 |
|---|---|---|
| Forehand/backhand, over the shots named | 133/137 | 99/101 |
| Forehand/backhand abstained | 6/143 | 42/143 |
| Forehand/backhand, abstentions counted as misses | 93% | 69% |
| Hybrid, abstentions counted as misses | 83% | 76% |
| Points matched one-to-one (re-stage, same code) | 61/69 | 61/69 |

So v2 agrees as well where it names a stroke but refuses about a quarter of them, and the
reviewer sees more "Unclear". 147 shots do not pin the threshold well: the five blocked
folds chose 0.69-0.91. Whether to keep v2 as the default, or use the rules classifier with v2
opt-in, is an open decision for the owner.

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

## 10. ball-heatmap-v2: two stages, three frames per pass (2026-11-28)

`ball-heatmap-v2` was trained by the separate v2 kit (`rally-ai-ball-training-v2`,
outside the repo) to fix v1's two measured problems: the far ball is under a pixel
at 512x288, and v1 costs 0.38 s a frame on this laptop. It is pinned and loads,
and it is **opt-in**; classic stays the default (results below).

### What it is

* A first-party network (BallNetV2, 239,699 weights per stage against v1's 1.95 M),
  trained from scratch on the owner's 2026-08-21 match. **Every training label was
  made by the classic tracker** (29,181 tracker-measured, 0 human), so the kit's own
  "found 97%" is agreement with the classic tracker, not accuracy.
* Two stages, the same design with separate weights, each a pinned ONNX fp32 file:
  * **coarse**: the whole frame reduced to 512x288 with area averaging;
  * **fine**: the far-court box (`FlightVolume.far_box(6 m, 24 px)`, widened by
    `ball.aligned_box` so the crop divides by 16 at the fine scale) cut from the
    **full** 1920x1080 frame and reduced x0.75 - 384x800 on this camera, where the
    far ball is about 2 px.
* Each pass takes three consecutive frames plus a background picture and returns
  the four best peaks `(x, y, score)` for **each** of the three frames. The tracker
  runs non-overlapping windows (3k, 3k+1, 3k+2): one pass per stage per three frames.
  Nothing is skipped - every frame gets its own answer.
* Background: the per-pixel median of the last 15 frames stored once a second, at
  each stage's own size; until 15 are stored, the median of the window's own three
  frames (which training also used 30% of the time).
* Peaks scoring 0.5 or more (`BallConfig.heatmap_threshold`) become candidates
  **with no size**. The fine stage is used inside its box; a coarse peak inside the
  box is dropped whenever the fine stage ran.
* Only the fp32 ONNX files are registered. The int8-static exports found **0 of 785**
  held-out balls (broken); int8-dynamic matched fp32 but ran slower here.
* `ball-heatmap-v2-compat` (registered too) is v2's coarse network behind v1's
  contract (three frames -> the middle frame's heatmap, torch). It runs through the
  v1 path unchanged (`--ball-model ball-heatmap-v2-compat`); it has neither the far
  stage nor the three-frames-per-pass saving, and was not measured here.

### Running it

```
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu   # onnxruntime is pinned there
python scripts/track_match.py match.mp4 ... --ball-detector learned --ball-model ball-heatmap-v2
python scripts/track_match.py match.mp4 ... --ball-detector hybrid  --ball-model ball-heatmap-v2
```

* `learned` + `--ball-region frame` (its default) runs both stages; `--ball-region
  far` (the hybrid's default) runs the far-court stage alone.
* `--ball-stride` must be 1 (one pass already answers three frames).
* Settings live in `HeatmapConfig` (`contract="v2"`, `fine_scale`,
  `background_frames`, `background_every_s`) and are all in the provenance name,
  e.g. `ball-heatmap-v2@... [v2 512x288+fine(6m x0.75) bg 15x1s]`, so the checkpoint
  fingerprint changes with the model or any setting and resuming under others is
  refused.
* `models.load_ball_peaks` checks both files against their own SHA-256 before
  onnxruntime is imported, and refuses a missing or different file. Copy
  `ball-heatmap-v2-coarse.onnx` and `ball-heatmap-v2-fine.onnx` into
  `%LOCALAPPDATA%/rally-ai/models`; never into the repo.

### Quality, 5250-5400 s, `--no-pose --stroke-classifier rules` (2026-11-28)

The same stretch, flags, clock offset (1.99 s) and scorer as section 9. Classic was
re-run on today's code and reproduced its 2026-11-27 figures exactly, so the v1 row
below (a replay run from section 9) is directly comparable. v2 rows are production
runs of `scripts/track_match.py`, not replays.

**Read these carefully:**

* The shot columns are **agreement with the SwingVision export** (29 shots: 14 far,
  15 near), a weak reference - not accuracy.
* The footage labels overlap this stretch at **one** point (5316.8 s). Every run
  found it as one point with the right server. One label cannot separate detectors.
* **This stretch is inside v2's training set.** v2 held out rallies in time blocks
  5, 10 and 14 of 20 (about 1371-1583 s, 2828-3194 s, 4226-4351 s); rallies
  p0241-p0248 (5258-5390 s) were trained on. v1 held out the last 15% of rallies,
  which includes this stretch. So v2 was measured where it should look its best.

| Run | recall | far | near | far precision | near precision | serves | measured ball frames (far / near of the net line) |
|---|---|---|---|---|---|---|---|
| Classic | 24/29 | 9/14 | 15/15 | 9/17 | 15/21 | 6/6 | 1,839 / 1,427 |
| v1 hybrid, far region 6 m (section 9) | 21/29 | 8/14 | 13/15 | 8/19 | 13/20 | 5/6 | 2,641 / 1,353 |
| v2 learned, both stages | 20/29 | 7/14 | 13/15 | 7/18 | 13/18 | 4/6 | 2,083 / 787 |
| v2 hybrid, far-court stage + classic | 22/29 | 8/14 | 14/15 | 8/19 | 14/21 | 5/6 | 2,287 / 1,511 |

* **Far-end shots did not improve**: 9/14 classic, 7/14 v2 alone, 8/14 v2 hybrid.
  The far-court stage adds measured far ball frames (+13% alone, +24% in the
  hybrid), and - as with v1 - the events stage, tuned on classic tracks, does not
  turn them into more far shots.
* v2 alone measures far fewer near-court frames (787 against 1,427). Why is not
  established; the training labels' near half was the weaker one (1,052 of 4,521
  checked labels), and the background here is a 15-second running median rather
  than the per-rally median training used.
* Points: every run staged the same 4 points as the reference, one-to-one.
* The kit's README asks for the hit and bounce thresholds to be retuned on v2
  tracks (on another stretch) before v2 is judged. That was **not** done here: these
  are identical settings, so the rows are comparable with each other and with
  section 9, and they may under-count what a retuned events stage would get from v2.

### Speed (i7-1165G7, onnxruntime fp32, 4 threads; the laptop was loaded and short of memory)

| Measurement | Value |
|---|---|
| Kit benchmark, quiet (random input) | coarse 0.061 s/pass, fine 0.130 s/pass = 0.063 s per output frame |
| Production detector on 1,200 real frames (5271-5291 s), loaded | coarse 0.119 s/pass, fine 0.237 s/pass = 0.119 s/frame of model time |
| Same run, reduction + crop + running medians | 0.051 s/frame |
| Decoding 1080p | 0.017 s/frame |
| Whole-stretch tracker chunk (9,000 frames) | classic 672 s; v2 learned 950 s; v2 hybrid 2,125 s (run while memory was short; not a fair figure) |

On the loaded machine the model ran about 2x the quiet benchmark, consistent with
the kit's own observation that load roughly doubles these figures. The v2 learned
chunk took 41% longer than classic (950 s against 672 s, under similar but not
controlled load): v2 replaces the classic detector's cost with its own, it does not
remove it.

### Verdict

**Classic stays the default.** v2 is about 6x cheaper than v1 per frame and its
far-court stage does find more far ball positions, but on the one stretch measured -
which it was trained on - it found fewer shots than classic alone or as a hybrid,
and no more far shots. What would change this, in order:

1. **Human ball labels**, especially far-end frames and frames where v2 and classic
   disagree, on a stretch neither model trained on (for example 4226-4351 s, held
   out from v2). Every label so far is the classic tracker's, so v2 is taught to
   copy the detector it is meant to beat.
2. **Shot-level footage labels** - each hit's time and end, checked on the video -
   for a held-out stretch. The point-level footage labels (one in this stretch)
   cannot separate ball detectors at all.
3. **Retuning the events stage on v2 tracks** on a separate stretch, then scoring
   here again.

## 11. Judging ball detectors on human labels: the blind task (`scripts/ball_label_task.py`)

Every figure above is agreement with a tracker, not accuracy. The labelling tool
(`#/label/<staged match>`) can also open a **blind** task: frames chosen from stretches
no learned model trained on, labelled with **no model's answer on screen**, then scored
offline for any number of detectors - including one trained later.

- **Which stretches.** v2 held out three blocks of rallies (`notebook_source.py`: 20
  equal blocks of clips by start time, blocks 5, 10 and 14): 1371-1586 s, 2828-3200 s
  and 4226-4361 s. v1 held out a *different* set (the last 31 clips by name,
  4916-5689 s) and **trained on all three v2 blocks**, so no stretch is held out from
  both; classic has no training. A v3 must keep these clips out of its training for its
  score to mean anything.
- **What is chosen** (`tracking.ball_task`): short runs of nearby frames (4 frames, 2
  apart), in weighted rounds so every prefix is a mix - detectors disagree (one has a
  ball and the other not, or more than 10 px apart), a ball in the far half, +/-3
  frames of a hit (SwingVision export, +1.99 s) or a bounce, a bridged ball, a fast ball
  in the near half, and a uniform random control.
- **Hidden.** The label file (`<match>.labels.json`, `"blind": true`) carries no stratum,
  and the tool shows no prefill and refuses to score; why each frame was chosen and what
  every detector said there are in `<match>.task.json` beside it.
- **Make:** `python scripts/ball_label_task.py make <staged.json> --labels-dir <dir>
  --stretches stretches.json --source NAME=<run work folder> ... --pair A,B ...
  [--export x.xlsx --clock-offset 1.99] [--frames 1100] [--block-weight BLOCK=N]`.
- **Label:** `python webapp/app.py --pending-dir <dir holding the staged match>
  --labels-dir <dir>`, then open `http://127.0.0.1:5000/#/label/<staged>.json`.
- **Score:** `python scripts/ball_label_task.py score <labels.json> --pending <staged.json>
  [--source v3=<run work folder>] [--json out.json]`. Per detector: recall and
  precision within 5 and 10 px, misses, false balls on frames a person said had none,
  and pixel error - overall, by stratum (`stratum:random` is the unbiased one), by
  block, by the image half the person clicked (a high near-court ball can sit above
  the net line and count as far), and by tag. Each detector is read on exactly the
  frame labelled, never a neighbour; a frame its track lacks is `not_covered` and
  outside its denominators. Unsure labels are set aside and counted.

### 11.1 A blind task for any test recording: `make-test` (`tracking.blind_task`)

The first task (`make`, above) was built around one match's named stretches, and
showed three weaknesses once scored: too few no-ball frames to judge false balls
(26-31, section 12), runs of four nearby frames scored as if independent, and no way
to weight the hard-case oversampling back to a whole match. `make-test` is the
sampling design that avoids them, for **any recording registered in the test split**
and tracked once per detector:

```
python scripts/ball_label_task.py make-test \
    --run hybrid=<hybrid staged.json> --run learned=<learned staged.json> \
    --run classic=<classic staged.json> --labels-dir <outside the repo> \
    [--work NAME=<work folder> ...] [--label-run hybrid] [--stretches stretches.json] \
    [--frames 600] [--min-no-ball 150] [--control-fraction 0.25] \
    [--run-length 3] [--run-stride 3] [--seed 2026]
```

- **Refusals** (`make_test` in `scripts/ball_label_task.py`): fewer than two `--run`s;
  a run not staged by the tracker; a recording whose split is not `test`
  (`blind_task.require_test_split` raises `NotATestRecording`; read-only, nothing is
  written to the split manifest); runs of different recordings (their SHA-256s
  differ); and a label file that already holds labels.
- **Population and clusters** (`blind_task.clusters_of`): every `run_stride`-th frame
  inside the stretches of play that *every* detector's track covers, grouped into
  clusters of `run_length` consecutive lattice frames. The cluster is the sampling
  unit, and each label carries its cluster's `run_id`, so scoring resamples clusters,
  never frames.
- **Strata, disjoint** (`blind_task.frame_strata`, `PRIORITY`): each frame gets one
  primary stratum by priority - detectors disagree on whether there is a ball; all
  have one but disagree on where (more than `disagree_px`, 10 px); near a hit or
  bounce; far half; bridged; fast in the near half; no detector has a ball; other. A
  cluster takes its frames' highest priority.
- **Control and hard cases** (`blind_task.design`, `systematic`, `allocate`): a
  systematic sample over all clusters in time order (`control_fraction` of the
  frames), drawn independently of the strata, so its plain mean is an unbiased
  reading; then systematic samples within each stratum sized by `DesignConfig.weights`
  (`other` has weight 0 and is reached only through the control).
- **No-ball minimum:** at least `min_no_ball_frames` (150) frames where some detector
  says there is no ball, topped up from the `no_ball` then `presence_disagree` strata.
  These are *candidate* frames chosen by the detectors; how many the person then
  labels as having no ball is known only after labelling.
- **`sampling_probability`:** each frame's cluster inclusion probability,
  1 - (1 - p_control)(1 - p_stratum), is stored on every frame in the hidden task file
  (task version 2, `blind_task.build`/`task_file`). `ball_task.score_task` uses it for
  its `population` section: rates weighted by 1 / `sampling_probability`, an estimate
  for the whole population the design sampled (None for a version-1 task).
- **What stays hidden:** the label file is exactly what `make` writes (`"blind": true`,
  no stratum); the design, every frame's reason and every detector's answer are only
  in the task file.

**Scoring changes** (`ball_task.score_task`, `score` command): detector pairs are
compared with a **cluster bootstrap** of the paired difference over run ids
(`ball_task.cluster_bootstrap`, `--resamples` 2000, `--seed` 0), replacing the
frame-level z of section 12; no interval with fewer than two clusters. A false-ball
rate is not reported below `--min-no-ball` no-ball labels (`MIN_NO_BALL_FRAMES`, 50) -
section 12's 26-31 no-ball frames would now be refused.

**No result yet:** this document reports no figure from a `make-test` task (whether one
has been labelled was not checked when this was written). The three test recordings (2026-08-21, 2026-12-01, 2026-08-18 part 2)
are never to be trained on.

### 11.2 Visibility tiers (`visibility_tier`)

A ball label may carry a finer state than visible / not visible
(`benchmark.VISIBILITY_TIERS`, added without a label-format version bump; older files
lack it). Each tier implies one `visibility`, and `benchmark` refuses a label whose
tier and visibility disagree:

| Tier | Key in the tool | Implies | Meaning |
|---|---|---|---|
| `visible` | 1 | visible | the ball is seen and placed |
| `partly_hidden` | 2 | visible | partly covered, still placed |
| `hidden` | 3 | not_visible | in play but cannot be placed (behind a player or the net tape) |
| `absent` | N | not_visible | no ball in play in the frame |

The labelling tool's tier buttons are in `frontend/src/label/LabelTool.tsx`. What the
`hidden` tier changes (`benchmark.is_hidden`):

- **Scoring** (`ball_task.score_task`): a hidden frame is not a no-ball frame, so it
  never counts towards a false-ball rate; it is reported apart as "ball placed on N/M
  frames where the ball was hidden". Labels with a tier also get a `tier:<tier>` group.
- **Training** (`benchmark.ball_training_rows`): a hidden label becomes visibility -1
  (nothing known) instead of a real negative, so an occluded ball never teaches a
  model that the ball is absent, while still replacing the tracker's row for that
  frame.

### 11.3 Events by court end, with cluster-bootstrap intervals (`benchmark_eval.events_by_end`)

`eval_tracker.py --benchmark labels.json` (`benchmark_eval`) also splits hit, bounce
and net matching by court end - near / far, or unknown when neither the label nor the
tracker says - with true positives, false positives, misses, timing median / P90 and
uncertain labels set aside, per end. Each precision, recall and F1 carries a 95%
**cluster-bootstrap** interval (`benchmark_eval.cluster_bootstrap`): the *complete
windows* are resampled, not the events, because neighbouring shots of one rally are
not independent. Settings are `BootstrapConfig` (`resamples` 2000, `seed` 0, `level`
0.95, `min_windows` 3), on the command line `--bootstrap-resamples` and
`--bootstrap-seed`.

**Three-window minimum.** A statistic gets an interval only when at least
`min_windows` (3) windows hold its terms (`_informative_windows`: for precision, a
window with a tracker event; for recall, one with a labelled event; for F1, either);
one window with events among several empty ones would otherwise give a zero-width
interval that claims certainty the labels do not have. Below that the output gives no
interval and a note naming the statistic and its window count. `BootstrapConfig`
refuses `min_windows` below 2. These are scores against human labels on footage; this
document reports no per-end figure yet.

## 12. First human-label result, and the 6.4.0 default (2026-11-29)

400 frames of the blind task were labelled by the owner: 369 with a visible ball, 31 with none, and 1 marked unsure (set aside). 74 were labelled on a neighbouring frame and are scored on that frame. A detection counts as right only if it is within 10 px of the click. `classic` is the current code and exists only for 4226-4361 s. `classic_fullrun` is the older full-match classic run, covering all three blocks. No v2 run covers 2828-3200 s.

| Detector | Recall (ball found) | Precision (a reported ball is right) | False ball on no-ball frames |
|---|---|---|---|
| classic (4226-4361 s) | 100/154 (65%) | 100/122 (82%) | 9/9 |
| ball-heatmap-v2 alone | 228/309 (74%) | 228/231 (99%) | 2/26 |
| **ball-heatmap-v2 + classic** | **274/309 (89%)** | 274/307 (89%) | 17/26 |
| classic_fullrun | 236/368 (64%) | 236/296 (80%) | 17/31 |

The fair comparison is on the same frames. Discordant pairs are frames where exactly one of the two is right.

| Pair | Frames | Only the first right | Only the second right | z |
|---|---|---|---|---|
| v2 + classic vs classic (4226-4361 s) | 139 | 32 | 0 | 5.7 |
| v2 + classic vs classic_fullrun | 278 | 64 | 1 | 7.8 |
| v2 + classic vs v2 alone | 278 | 52 | 28 | 2.7 |

By stratum, the hybrid's recall was far 98%, random 100%, near_fast 88% and event 91%. Classic's on the same stratum, 4226-4361 s only, was 75%, 86%, 82% and 93%.

What this settles and what it does not:
- **Ball positions: settled.** v2 + classic finds the ball far more often than classic, on frames neither trained on. That is enough to change the default.
- **Phantom balls are not settled.** There are only 26-31 no-ball frames. The hybrid reported a ball on 17 of 26 and v2 alone on 2 of 26; classic reported one on all 9 of its no-ball frames.
- **Shots are not settled.** Better positions have not yet turned into more shots: agreement with the export across the two judged stretches is 38/49 for the hybrid against 37/49 for classic. That is the events stage (`ball-v3-ideation.md`, D1).
- **Cost.** A v2 chunk took about 41% longer than classic (section 10).

**6.4.0 default.** `track_match.py` without `--ball-detector` now uses `hybrid` with `ball-heatmap-v2` (far-court stage, background 15x1 s), matching the run judged here.
- **Weights or onnxruntime missing:** it falls back to classic and prints a line saying so.
- **Any ball option named** (`--ball-detector`, `--ball-model`, `--ball-region` or `--ball-stride`): a missing model is an error instead. Learned-only options with `--ball-detector classic` are refused.
- **Resuming checkpoints from an earlier default (classic):** the run carries on with classic, with a printed line, rather than being refused. `--force` tracks again with the new default.
- **Re-staging with the default:** records the checkpoints' detector without a note.
- `--ball-model` defaults to `ball-heatmap-v2`; v1 is available by name.

## 13. What the 6.4.0 default costs, measured (2026-12-02)

First measurements with 6.5.0's per-stage timing files, on the 2026-12-01 night match (1080p, 60 fps) on the owner's laptop (Intel i7-1165G7: 4 cores / 8 threads, 2.8 GHz base, up to 4.7 GHz in short bursts; Windows "Balanced" power plan).

| Run | What ran | Ball detector, ms per frame | Whole tracker, s per video minute |
|---|---|---|---|
| 3 min (10:00-13:00), 38 min wall | full tracker, default (v2 + classic), with pose | 150 (both chunks) | **754** (ball detector 78%, players 8%, decode 7%) |
| 30 s (10:20-10:50), 4 min wall | full tracker, default, no pose | 96 | 465 |
| 10 s, detector alone | classic | 67 | 242 (detector only) |
| 10 s, detector alone | v2 alone (whole picture + far crop) | 147 | 529 (detector only) |
| 10 s, detector alone | v2 + classic (far crop only) | 91 | 328 (detector only) |

**Reading.** The default detector is not slower inside the tracker than alone. The same 30 seconds ran at 96 ms a frame through the full tracker, close to the 91 ms measured alone. What differs is **how long the machine has been under load**: the 38-minute run held 150 ms a frame from its first chunk to its last, while the short runs started on a cool machine. Under sustained load the processor sat at 97-100% of its 2.8 GHz base (Windows "% Processor Performance"), with no burst headroom; the 150 / 96 ratio (1.56) is about what losing the burst clock would cost. **Use the long-run figure for planning:** about 754 s per video minute, so a 100-minute match takes about 21 hours with the default detector on this laptop, against about 6.5-8 hours with classic. Short timing tests on this machine overstate speed and should be repeated over at least one full chunk.

**Not yet tested:** whether a higher-performance power mode holds a higher clock when plugged in; thread settings (see 13.1); and the speed steps in `V3_AND_FUTURE_TEST_PLAN.md` section 4.

### 13.1 Thread spinning off (2026-12-02)

onnxruntime and PyTorch keep their worker threads spinning between calls by default. The same 30 s (10:20-10:50, full tracker, no pose) was run twice, back to back:

| Setting | s per video minute | CPU seconds | ball detector | players |
|---|---|---|---|---|
| default | 465 | 663 | 174 s | 41 s |
| onnxruntime `session.intra_op.allow_spinning=0` and `inter_op` likewise, `OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0` | **404** | **336** | 165 s | 17 s |

Every saved ball candidate (1800 frames, 112 candidates) was identical between the two runs. So spinning off is 13% faster on the clock, uses half the CPU (less heat, which matters under the sustained-load slowdown above), and changes nothing tracked. The overnight runs from 2026-12-02 use it through a launcher outside the repo (`Documents\rally-ai-runs\quiet_threads.py`); making it a tracker setting is speed step S1 in the test plan.

**Calibration at 0 s:** the 2026-12-01 recording's calibration over its first 8 s abstains ("the lines found do not fit a tennis court in any arrangement"), while single frames from the same seconds, and the blend from 10 s, calibrate. The overnight run starts at 10 s (the first shot is at 39.6 s). Why the blend fails there is not yet known; a run that abstains at its start should try a later moment rather than stop (a follow-up).

## 14. ball-heatmap-v3 on human labels (2026-12-11)

`ball-heatmap-v3` was trained on 2026-08-18 part 1 only (7,030 labels, all from the classic
tracker's confident balls, none human), so 2026-08-21 is a fair test of it. Scored on the
2026-08-21 blind human labels (the three blocks at 1371-1586, 2828-3200 and 4226-4361 s;
368 frames with a visible ball, 31 with none), with v2 re-run on the same code. "Found" is
any ball in the frame; "right place" is within 10 px.

| Detector | Found (of 368) | Right place | Placed more than 10 px off |
|---|---|---|---|
| classic | 279 | 236 | 43 |
| v2 alone | 272 | 271 | 1 |
| **v2 + classic (default)** | **338** | **313** | 25 |
| v3 alone | 169 | 169 | 0 |
| v3 + classic | 298 | 255 | 43 |

Paired on the same design frames (cluster bootstrap, hit within 10 px): v2 + classic beats
v3 + classic by +0.18 (95% interval +0.11 to +0.27), and v2 alone beats v3 alone by +0.29
(+0.20 to +0.37). v3 is weakest at the far half (106/232 against v2's 185/232) and on balls
the tracker had to bridge (7/27 against 21/27); it is never wrong when it answers (0 wrong
placements). The earlier figures (v2 + classic 335, classic 276, v2 alone 266) came from
older code. False-ball rates are not reported: 31 no-ball frames, and the scorer needs 50.
**v2 + classic stays the default.**

The likely reason, read from the training run and not tested: v3 learned only balls classic
was already sure of, on another court, so the hard far and bridged balls were never taught;
v2 had 29,181 labels on 2026-08-21 itself. What v3 trains on next is the owner's decision:
human labels on part 1 aimed at the far end and at frames classic missed (training stays on a
train recording), or 2026-08-21 minus its labelled stretches (in-domain, like v2, but it then
no longer tests another court).
