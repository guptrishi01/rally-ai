# Match day: recording a match and getting it into Rally AI

A short runbook for the prototype. It was rehearsed on 2026-12-09 against a
3.5-minute clip of a real recording (2026-08-18 part 2) on the laptop, with the
server on a scratch data folder; what that rehearsal did and did not cover is at
the end. Read **"The one thing to know"** first: it decides which upload path you use.

## The one thing to know: the phone sends it, the laptop tracks it

Since the video-only fix (2026-12-09, after the rehearsal), the phone companion
(`/mobile`) **can send a match with only a video**. With no export attached, the form
asks the tracker's questions (your name, which end you started at, each player's hand)
and uploads the video. The laptop then lists it under **Tracking from video** on
Overview as **Ready to track**, and **nothing starts until you press Start there**:
tracking is hours of CPU and one match at a time, so it is never started from the
phone. You choose the ball detector at that moment.

| You have | Upload with |
|---|---|
| Video only (the expected case) | the phone companion, then **Start** on the laptop's Overview |
| SwingVision export (+ optional video) | the phone companion, or the dashboard's import form |
| Video only, phone path not working | **Fallback:** copy the video to the laptop and use the dashboard's **No export - track the video** form |

## The week before

1. **Run from a checkout nobody is editing.** `python webapp/app.py` runs Flask's
   debug reloader on the laptop; it restarts the server whenever a source file
   changes, which cuts any upload in progress. (Tracking itself is a separate
   process and survives a restart.)
2. **Build the frontend once:** `cd frontend && npm run build`.
3. **Check the model files** are in `%LOCALAPPDATA%\rally-ai\models\`:
   `yolo11n.pt`, `yolo11n-pose.pt`, `ball-heatmap-v2-coarse.onnx`,
   `ball-heatmap-v2-fine.onnx`, `stroke-logreg-v2.json`. Without the two `.onnx`
   files (or without `onnxruntime`), tracking falls back to the classic ball
   detector and says so in its log; without the stroke file, strokes are named
   by the rules alone, with a printed line.
4. **Free disk space:** the laptop keeps one copy of the video in `data\media\`,
   plus the upload's own copy while it arrives (the phone's chunks in
   `data\submissions\`, deleted once the video has moved). Keep at least three
   times the video's size free.
5. **Power settings:** plugged in, and sleep set to **Never** while plugged in.
   Tracking runs overnight; a sleeping laptop stops it.
6. **Optional, recommended:** keep a separate data folder per season with
   `python webapp/app.py --data-dir D:\rally-ai-data` (database, staged matches,
   uploads, footage and phone pairing all go there).

## At the court

1. **Consent:** ask the other player before recording. The camera sees both sides.
2. **Mount the phone** on the fence behind the **middle of a baseline**, landscape,
   as high as it goes, with both baselines and both sidelines in frame. The far
   baseline must sit clearly above the net tape in the picture.
3. **Record the full match in one file if you can**, sound on, never only an app's
   condensed "rallies" video. Film **20-30 seconds of the empty court** before the
   first serve. Do not touch the camera during play; if it is bumped, note the time.
4. **Write down** (the form asks for them): date, opponent, result, which end you
   started at (near = the camera's end), each player's hand, who served first in
   each set, the **final score** (it is what games and sets are checked against),
   and what you were wearing.
5. **Camera check (laptop only):** Overview -> camera check takes a photo or a few
   seconds of video and says whether the court can be measured. It is not on the
   phone page, so it needs the laptop at the court, or a photo checked at home the
   night before from the same mount. **Prefer five seconds of video:** the check
   reads it three ways (all 9 frames blended, then two interleaved halves) and
   reports a court only when at least 2 readings put it in the same place. A photo
   is read as it is, scaled and cropped; a court found by only one of those is shown
   as **"Court not confirmed"** with a fix item asking for video. A clip with fewer
   than 4 *different* frames (a very short clip, or one that repeats frames) is read
   like a photo; repeated frames are dropped and the result says how many. It takes
   about 10-20 s for a photo and 20-45 s for a clip on this laptop.
   - **"Could not confirm the court"** means a court was found, but the readings put
     it in different places or too few of them found it. **"Could not measure the
     court"** means no reading found one. Either way no court is reported.
   - **With a neighbouring court in view** it mostly abstains ("Two courts may be in
     view, or straight edges elsewhere fit as well as the court", or "Two different
     court placements fit ..."): on 2026-08-18 part 2 it abstained on 17 of 24 checks
     and showed no wrong court (before the agreement check it showed a wrong one in 5
     of 24); on two single-court recordings it found the right court in 24 of 24.
     Whenever that is the reason, the first hint is **"Frame only the court you will
     play on"**: stand behind the middle of its near baseline and aim straight down
     it, so the neighbouring court's lines are at the edge of the picture or out of
     it. Then check again.
   - An abstention means "look again", not "this will fail" - the tracker confirms
     the court across moments minutes apart, which a pre-match check cannot. A wrong
     court that every reading agrees on is not ruled out.

## After the match: upload

**Video only, from the phone (the expected case):**

1. On the laptop, start the dashboard with `python webapp/app.py --lan` (add
   `--data-dir ...` if you use one) and open http://127.0.0.1:5000. On Overview, press
   **Pair a phone** and scan the QR code with the phone (same Wi-Fi).
2. On the phone: date, opponent, result, the final score if you know it, then
   **attach the video only**. A **For the tracker** box appears: your name, the end
   you started at (camera end or far end), your hand and your opponent's. Tick the
   consent box and press **Upload to the laptop**. A missing answer is refused on
   the phone before anything is sent. The upload carries on after a dropped
   connection; every byte is checked (SHA-256) before the laptop keeps it.
   - **If the phone says "This phone was unpaired on the laptop. Pair it again -
     the upload will carry on."**: press **Pair a phone** on the laptop again and
     scan the new code with the same phone. The phone tells the laptop which pairing
     it had, so the upload stays its own and carries on from where it stopped (if
     the page was closed, it asks for the same video again and sends only what is
     missing). This works once per unpairing, and only on the same phone and
     browser.
   - **Do not use the phone's own "unpair" link mid-upload.** That is a fresh start:
     the phone forgets the upload's pairing, and the upload has to be sent again
     (remove the old one on the laptop with *Drop*).
3. Once every byte is there, the phone shows **Verifying and staging on the laptop**
   (or **Still staging on the laptop** for a long video). Leave it: it checks back by
   itself. While the laptop is staging, the upload cannot be removed or changed: a
   *Start over* then says "The laptop is already staging this match, so it can't be
   removed from this phone now", and keeps the upload. Once staging finishes, the
   match can be removed on the laptop.
4. The phone ends on **On the laptop, ready to track**. Pros, cons and notes typed on
   the phone are kept with the tracking job (the tracker itself never sees them) and
   written onto the match when tracking stages it, so they are in the Journal once
   you finalize. Anything you type into the staged match yourself before then is
   kept, not overwritten.
5. On the laptop, Overview -> **Tracking from video**: the match shows **Ready to
   track**, "sent from the phone". Choose the ball detector (below) and press **Start
   tracking** when the laptop can be left to it. Only the laptop itself can press
   Start, Resume or Dismiss; a paired phone cannot (and the phone page offers none of
   them). One Start is one tracking run: pressing it again (or
   in a second dashboard window) is refused with "This match has already been started
   - resume it instead if it stopped." If another match is still being tracked, Start
   is refused - press it when that one finishes. **Dismiss** removes the waiting job
   (the video stays in `data\media\`).
6. **Two matches against the same opponent on the same day** are two matches: send
   each video from the phone as usual. The second is filed as `<date>_<opponent>_2`
   with its own folder, and each gets its own card. A waiting or running tracking
   job keeps its name until it stages, so an export of another match that day,
   imported meanwhile, is filed as the next number rather than taking it.

**Fallback: video only, from the laptop.** If the phone path is not working: copy
the video from the phone to the laptop (USB cable and the Windows Photos import, or any
file transfer you trust; check the copy's size matches), then Overview -> Load data ->
**No export - track the video**. Choose the video, fill in the same answers and the
ball detector, and start; it starts at once. The form works only on the laptop itself.
A wrong answer is refused before anything is saved, and a second match is refused while
one is being tracked. If the phone did get the same video (same file name, date and
opponent) to the laptop and it is waiting there, the form refuses rather than overwrite
the phone's checked copy: "This video is already waiting to be tracked on the laptop -
press Start tracking on its card under Tracking on the Overview." Do that instead. A
*different* video against the same opponent that day is not refused: it becomes a
second match (`..._2`). So do not rename the copy - with another name it would be
tracked as a second match beside the phone's.

**With a SwingVision export:** pair as above, attach the `.xlsx` (and the video if you
want Film Review), tick consent and upload; it is staged for review straight away.
Review stays on the laptop.

## Tracking overnight

- It runs as its own process; the Overview card shows the stage, chunks done,
  minutes of video done, speed and tracking time left (it appears after the first
  chunk, which is 150 s of video). It counts tracking only: assembling the points
  afterwards takes up to ~15 minutes more on a full match (the landing fits), and
  shows "unknown" time left while it runs.
- **Which detector (chosen at Start, or on the fallback form):**
  - **Default** (learned ball model with the classic one): the screen says "about
    7-12 hours for a 90-minute match". Measured 282-468 s per minute of video on a
    quiet laptop (speed lab overnight 2026-12-02/03, and 2026-12-02).
  - **Classic**: "about 4-8 hours for a 90-minute match". Roughly 2-3 times quicker
    (2.7x on the rehearsal clip) but finds fewer bounces, so more points come back
    with no winner (6 of 7 on the rehearsal clip against the default's 2 of 5; the
    cluster comparison of 2026-12-05 found fewer serves and points too).
  - Both are estimates, and the screen says so: a busy, hot or unplugged laptop can
    take about twice as long (in the rehearsal, with other heavy jobs running, the
    default took 1143 s and classic 421 s per minute of video). Start it as soon as
    you are home, close everything else, and if the default would not finish by the
    time you need it, choose classic.
- **If it stops** (laptop restarted, closed, crashed), the card says
  **interrupted**. Press **Resume**: finished chunks are kept, so it carries on
  (rehearsed: the court calibration and finished chunks were reused). Nothing
  restarts on its own.
- **If it fails**, the card shows the error line; the full log is
  `<data>\pending\tracking_work\<match>.log`.
- **By hand (optional):** the same run from the command line:
  `python scripts/track_match.py <video> --host <you> --guest <them> --host-starts near --result W --date YYYY-MM-DD --opponent <them> --score "6-4, 6-3" --ball-detector classic --pending-dir <data>\pending`
  (the dashboard offers the same two detectors; the command line has more options).
- **Cluster alternative:** the same `scripts/track_match.py` command on a GPU node
  with `RALLYAI_ORT_PROVIDERS=CUDAExecutionProvider` measured **105-128 s of wall
  time per minute of video** for the default (hybrid) on L40S nodes shared three or
  four jobs at a time - roughly 3 hours for a 90-minute match - against 106-129 s
  for classic on CPU nodes and 70-82 s for the learned model alone, over the 11
  cluster runs of 2026-12-05 (four recordings). The ball detector is 69-78% of the
  wall time on a GPU node, and hybrid includes the CPU-bound classic detector, so a
  GPU makes the default no faster than classic on a CPU node. **Getting the result back is not rehearsed:** the
  staged JSON records the video's and the work folder's absolute paths
  (`source_file`, `tracking.video.path`), so a file staged on the cluster points at
  cluster paths. The likelier route is to copy the cluster's work folder
  (`tracking_work\<video>_<hash>_<range>\`) into the laptop's
  `<data>\pending\tracking_work\`, put the same video in `<data>\media\<match>\`, and
  run the same command on the laptop with `--restage` (about 15 minutes, no
  tracking). Try it on an old match before relying on it. Film Review looks for the
  recording at the path the staged file names, then by its file name in
  `<data>\media\<staged file name without .json>\`.

## Review (the next day)

1. Overview -> **Staged, not yet loaded** -> open the match.
2. **Every point needs you.** A point the tracker was not confident about has no
   winner at all; choose how it ended. Confident ones still need a confirm. Use the
   footage beside each point. Expect this to take a while for a full match
   (130-odd points).
3. **Games & sets** depends on the path. For a **SwingVision import** it is a review
   step: it compares the games built from the points with the final score and lists
   every game that does not finish by the rules, to settle by confirming points or by
   an explicit decision. For a **tracked match** (video only) there is no such step:
   the tracker builds games and sets from who served, from which end and side, and
   checks them against the final score you entered; at finalize they are recounted
   from the winners you confirmed. So for a tracked match, the final score you type
   at upload is what keeps games and sets honest.
4. **Finalize** becomes available only when no point (and, for an import, no game)
   is left open. Finalizing twice is refused ("already loaded"), so nothing is
   duplicated. After finalizing, the tracking card on Overview says **Loaded** with
   the match number, and no longer offers a review.

### Footage review (experimental)

Before (or during) review you can watch the recording with the tracker's reading
drawn over it: Overview -> the tracking card -> **Footage review (experimental)**
(or `#/match-review/<staged file>`). It works on a staged match that Rally AI tracked
itself; a SwingVision import is refused, because its shot times do not index a
video. What it shows, all on the video's own clock:

- **Over the video:** where each shot landed (for 1.5 s, projected through the
  court calibration) and the shot just hit, in words (hitter, stroke, result).
- **A court map that fills in as it plays**, in court metres with the camera's end
  at the bottom. Shape is the stroke, colour the hitter, and the line the one
  provenance rule: filled measured, dashed interpolated, dotted inferred, grey "?"
  unknown. A landing **estimated from the ball's flight** (physics-v1) is its own
  symbol, a dotted ring with a cross, and is counted apart from seen bounces.
- **Running figures:** points so far, shots in points, the current point's shots,
  your first serves in (only those whose result was read; the rest are counted as
  unknown), your stroke mix.
- **Points won only once confirmed:** a point's winner appears only after you or
  the footage check confirmed it. Until then it says *awaiting review* (or *no
  confident winner*), and the running total counts confirmed points only.

Corrections made in review are applied. No ball speed is shown. Without the
recording on disk, the figures and the map still work from a slider. A browser that
cannot decode the video (iPhone HEVC in a browser without HEVC support) gets a
notice, and the figures still follow the video's clock.

**Limits.** A staged match keeps each shot's hit time, not its bounce time. A
landing therefore appears when its shot is hit, not when the ball lands. Nothing
on this page is a statistic: it is the tracker's reading before review.

## After finalize

Statistics, Journal, Film Review (footage, highlight reels for a tracked match) and
the raw data export (Film Review, or `GET /api/matches/<id>/export?format=json|csv`)
all read the finalized match. Rehearsed: every one answered, and a five-rally reel
rendered in under a minute.

- **Film Review plays a tracked match's own recording**, wherever it was tracked
  from: the copy in `data\media\` for a phone or dashboard upload, or the original
  file for a match tracked with `scripts/track_match.py` (it is streamed from there,
  not copied, and can be seeked). Two matches against the same opponent on one day
  each show only their own video.
- **If the recording has been moved or deleted**, the match is listed under **No
  footage to play** with "The recording this match was tracked from (<name>) is not on
  disk any more: not where it was tracked from, nor in data/media/<folder>/. Put it
  back in either place to watch it here." The highlights and download panel is shown
  only with a playable video, so until then use the export link above.
- These Film Review changes (2026-12-10) are covered by the web app's tests
  (`tests/webapp/test_film_review_media.py`), not by a rehearsal. Figures on Statistics count up as they scroll into view,
so a tile you have not scrolled to may briefly read 0. The AI tips (Journal) cost API
money and are opt-in.

## What is not verified

- **No real iPhone test yet:** the phone page was driven in phone-sized Chromium and
  WebKit windows on the laptop, not on an iPhone over Wi-Fi. The video-only phone path
  was rehearsed through the phone's own API calls from the laptop (pair, 8 MB chunks,
  SHA-256, complete) with the 148 MB rehearsal clip, then started from the Overview card
  with the classic detector (see `video-only.md` in the 2026-12-09 report folder).
- **Pros, cons and notes from the phone reaching a tracked match** is covered by the
  web app's unit tests (`tests/webapp/test_video_only.py`) only; it was added after
  the rehearsal and has not been through a real tracking run.
- **The 2026-12-10 fixes** (re-pairing after the laptop unpairs a phone, no removing
  an upload while it stages, one run per Start, the track form not overwriting a
  phone's waiting video, Film Review's own recording, the camera check's wording) are
  covered by unit tests only. The phone page must be rebuilt (`npm run build`) for its
  part of them, and none was tried on a real phone. The same holds for the 2026-12-11
  changes (laptop-only Resume/Dismiss/track form, a second same-day match as its own
  match, a tracking job holding its name, nothing kept for a phone's own unpair).
- **No full-length new match rehearsed:** only a 3.5-minute clip. Hours above are
  from earlier whole-match runs, not this rehearsal.
- **Accuracy:** tracked winners, strokes and far-end hits are guesses that review
  exists to correct; they have been measured on very few matches, mostly one court
  in daylight. A night match or another court has been tracked once (2026-12-01)
  and was weaker.
- **Camera check vs. tracker:** see the caution above; they can disagree.
