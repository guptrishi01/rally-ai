# Capture protocol: recording matches so real-condition data accumulates

The tracker's thresholds were tuned on **one** recording: one blue hard court, daylight,
one fence-mounted phone behind one baseline (2026-08-21). The robustness bench
([robustness-bench.md](robustness-bench.md)) can only *simulate* other conditions. Every
new match recorded with the notes below becomes a real test case instead, and the
first few in each new condition matter far more than the hundredth in the old one.

Consent comes first, as always: get the other player's verbal consent before recording,
since the camera sees both sides of the court.

## 1. What to record

**Always the full-length recording**, never only an app's condensed "rallies" export
(that export drops every point that is not a rally; see
[condensed-export.md](condensed-export.md)). One continuous file per match if the
phone allows; if it stops, keep every part and note where each starts.

**Before the first serve, film 20-30 seconds of the empty court.** Calibration blends
several seconds of frames by median; an empty court gives it every line, including the
far baseline. Do the same after any time the camera is touched.

**Do not move the camera during the match.** If it is bumped or re-aimed, note the
time (to the minute) - the tracker re-calibrates per chunk and says when the court
moved, and the note lets that claim be checked.

**Keep sound on.** The tracker times hits from ball-strike sounds as well as the picture.

### Which conditions to collect first

In rough order of what the bench says is least known (see its results):

1. **Dusk and night under floodlights.** The bench's night copy stopped calibration
   altogether (the lines fell below the line finder's brightness floor). A real night
   match is the single most informative recording to add.
2. **Another court colour** - clay, green hard court, a different blue. Colour is only
   simulated so far.
3. **Another camera height and distance**, including a deliberately low one (a bag on
   the bench) and a high one (a tall fence). The far end is the weak part even of the
   reference recording.
4. **A wide-angle (0.5x) lens**, once with the phone's lens correction on and once off,
   if the phone allows it. The bench showed lens distortion can move the near corners
   by tens of pixels while the fit still looks tight.
5. **Lower settings**: 30 fps and 720p, on the same phone, same court, if a match can
   be split that way. Halves the decode cost if they hold up.
6. **Wind** (a moving fence), **low sun** (long shadows across the court), **rain or a
   wet court** (glare), and **indoor** courts.
7. **Doubles** - not supported by the tracker today, but footage is cheap to keep.

## 2. Metadata to note (one file per match)

Write a small JSON or text file next to the video, named after it
(`<video name>.capture.json`). Everything is optional except what is marked; anything
not noted is simply unknown later, never guessed.

| Field | Example | Why |
|---|---|---|
| `video` (required) | `2026-12-03_evening.mp4` | Which file this describes. |
| `date`, `start_time_local` (required) | `2026-12-03`, `18:40` | Sun position; matches with the app's export. |
| `venue`, `court` | `Park courts`, `court 3` | Same court twice = a clean comparison. |
| `indoor` | `false` | |
| `surface`, `surface_colour` | `hard`, `green/red` | The conditions check measures colour; this is the label for it. |
| `lighting` | `daylight overcast` / `low sun` / `dusk` / `floodlights` / `mixed` | The single most useful label. |
| `floodlight_change_time` | `19:05` | When lights came on or the sun set mid-match. |
| `weather` | `windy, dry` | Wind shakes a fence mount. |
| `camera_device`, `lens` | `iPhone 15`, `1x main` / `0.5x ultra-wide` | |
| `lens_correction` | `on` / `off` / `unknown` | Lens distortion is invisible to the old fit check. |
| `resolution`, `fps`, `hdr`, `stabilisation` | `1920x1080`, `60`, `off`, `off` | HDR and stabilisation both change pixels the tracker relies on. |
| `mount` | `fence clamp`, `tripod`, `bag` | |
| `camera_height_m`, `distance_behind_baseline_m`, `lateral_offset_m` | `2.5`, `3`, `0` | Even rough numbers; measured with a tape is better. |
| `camera_end` | `near = north end` | |
| `camera_moved_at` | `["00:41 bumped"]` | Times from the start of the video. |
| `players` | `{"host": "Tamsin", "host_shirt": "grey", "guest_shirt": "navy"}` | Identity by appearance across ends. |
| `format`, `final_score` | `best of 3, ad, 7-point TB`, `7-6(2), 6-2` | Pass to `--score` and the format flags. |
| `swingvision_export` | `SwingVision-match-....xlsx` | A weak reference, but a free one. |
| `notes` | `ball machine warm-up first 5 min` | Anything odd. |

A minimal example:

```json
{
  "video": "2026-12-03_evening.mp4",
  "date": "2026-12-03", "start_time_local": "18:40",
  "venue": "Park courts", "court": "3", "indoor": false,
  "surface": "hard", "surface_colour": "green",
  "lighting": "floodlights", "weather": "calm, dry",
  "camera_device": "iPhone 15", "lens": "1x main", "lens_correction": "on",
  "resolution": "1920x1080", "fps": 60, "hdr": "off", "stabilisation": "off",
  "mount": "fence clamp", "camera_height_m": 2.5, "distance_behind_baseline_m": 3.0,
  "camera_moved_at": [],
  "players": {"host": "Tamsin", "host_shirt": "grey", "guest_shirt": "navy"},
  "format": "best of 3, ad, 7-point tiebreak", "final_score": "6-4, 6-3",
  "swingvision_export": null, "notes": ""
}
```

## 3. After recording

1. Keep the original file untouched and **outside the repository** (footage never goes
   in it). Copy, never re-encode, when moving it.
2. Track it as usual: `python scripts/track_match.py <video> ... --score "<final score>"`.
   Read the staged notes: the camera-setup score, the retraining note (it compares the
   court's brightness and colour with the reference) and any UNDETERMINED notes.
3. If the conditions are new, measure them and keep the result beside the metadata:
   `python scripts/measure_conditions.py sample <video> <samples.jsonl> --calibration ...`.
4. Label a few points **from the footage itself** (who served, who won, when ends
   changed) and score with `scripts/eval_tracker.py --footage-labels`. Ten labelled
   points in a new condition are worth more than any number of simulated ones.
5. Re-run the bench's calibration sweep on a short window of the new recording
   (`scripts/robustness_bench.py calsweep <video> --window N=START:END --out <dir>`)
   to see how much margin that footage has before calibration fails.
6. When a condition has two or three labelled matches, it can join the conditions
   reference and the ball model's training set (docs/ball-model-training.md).
