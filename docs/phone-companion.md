# Phone companion — architecture

Status (2026-11-27): **phase 1 built** (pairing store, token-gated
submissions API with resumable chunked uploads, `--lan`, `_stage_match()`
shared with the web form) and **the pairing + upload half of phase 2
built** - see "What is built" at the end. Not built: the offline
metadata-only queue as a separate step, transcode/overlay crop (phase 3),
the progress dashboard and streak (phase 4). Written 2026-11-14.

## The problem

Getting a match into Rally AI currently takes four manual steps: export the
spreadsheet and the recording from SwingVision, push both to Google Drive,
go home, download them, then fill in the intake form and upload. The
information that matters most — how the match actually felt — is entered
hours later, from memory.

The cause is that **capture and transfer are the same step today**. Separate
them and the Drive round-trip disappears.

## Shape of the solution

A small phone app captures the match at the court and queues it. A laptop
that is asleep in another building is no longer in the critical path.

```
  At the court                 At home, same Wi-Fi
  ------------                 -------------------
  fill the form                open the PWA
  submit  ──────────┐          attach xlsx + video
                    │          push  ──────────────┐
            queued locally                         │
            (metadata only)                        ▼
                    └────── metadata syncs ──► Rally AI (Flask)
                            when reachable         │
                                                   ▼
                                       ingest → footage verify
                                       → review → finalize
```

The dashboard stops being an intake form and becomes a progress view.

## Decisions, and why

| Decision | Choice | Why |
|---|---|---|
| App type | **PWA**, served by Flask at `/mobile` | iPhone + free rules out everything else: native iOS needs a Mac (we're on Windows), and a free Apple account expires apps every 7 days. A PWA costs nothing, installs to the home screen, works offline, and ships from the server that already exists. |
| What is queued at the court | **Metadata only** | iOS Safari can evict site storage. Match notes are irreplaceable; the video is still sitting in Photos. Queueing ~400 bytes cannot fail the way queueing 11 GB can. |
| When files are attached | **At home, over Wi-Fi** | They were never going to upload over cellular anyway. This removes Drive without pretending an 11 GB cellular upload is reasonable. |
| Handoff | Phone pushes; dashboard displays | A phone finding a laptop on a home network is far more reliable than the reverse, which needs the phone to run a server at a stable address. |
| Upload | **Chunked and resumable** | A full recording is ~11 GB. A single POST that dies at 80% is unacceptable, and iOS Safari will not reliably hold one connection that long. |
| Compression | **Laptop-side**, after upload | ffmpeg is already a dependency (footage verification). Doing it on-device would need WebCodecs, which is awkward on iOS, and the laptop has to touch the file regardless. |
| Review | Stays on the laptop | Shot tables and footage verdicts need a real screen, and a phone-sized review invites exactly the skim-past-it behaviour the gate exists to prevent. |
| Streak | Weeks containing a match, keyed on the entered match date | Playing is what counts; review chores must not be able to break it. |
| What counts as a match | Only a match with a SwingVision export | "A match doesn't count unless it can be logged." Unrecorded play is practice or hitting with friends, which belongs in notes rather than the record. |
| Score | **Per-set, typed at the court, used as ground truth** | The reconstruction gets the scoreline wrong (3 set-completions on a 2-set match) and `quality_check` can currently only compare it against SwingVision's own Sets sheet, which is not independent. A typed score is the one external reference the pipeline has never had. |
| Progress UI | Both, with the phone as the daily surface | Duolingo works because it is on the phone you already check. A streak you only see at a laptop is not doing much. |
| Notifications | One weekly nudge, best-effort | Fires only when the week is nearly over with no match logged. Needs the laptop awake to send, so a missed nudge is not a bug. |

## Submission lifecycle

A submission is the unit the phone owns until the server accepts it.

| State | Where | Meaning |
|---|---|---|
| `draft` | phone | Being filled in. |
| `queued` | phone | Submitted at the court. Metadata saved locally; nothing sent. |
| `awaiting_files` | server | Metadata reached the laptop. Visible on the dashboard. |
| `uploading` | both | Chunks in flight; resumable. |
| `staged` | server | Files complete, `ingest()` ran, a pending JSON exists. |
| `failed` | both | Something went wrong; the reason is kept and it can be retried. |

**Metadata syncs as soon as the laptop is reachable, ahead of the files.**
That is what lets the dashboard say *"Match vs Alex on 14 Nov — awaiting
files"* without the laptop having to interrogate the phone. The files then
attach to a record the server already knows about.

## API surface

New routes, all requiring a paired token. Existing routes are untouched.

| Route | Purpose |
|---|---|
| `POST /api/pair` | Exchange a short-lived pairing code for a device token. |
| `POST /api/submissions` | Create from metadata. Carries a client-generated idempotency key. |
| `GET /api/submissions` | List; drives both the dashboard banner and phone reconciliation. |
| `PUT /api/submissions/<id>/files/<slot>` | Upload a chunk (`Content-Range`, `X-Chunk-SHA256`). Re-sending a chunk is a no-op; a damaged one is refused (422). |
| `POST /api/submissions/<id>/files/<slot>/sha256` | Declare the whole file's SHA-256; the laptop hashes its copy and answers verified (200), not complete yet (202) or mismatch (422). |
| `DELETE /api/submissions/<id>/files/<slot>` | Drop one file so it is sent again from zero (after a mismatch). |
| `POST /api/submissions/<id>/complete` | Every file present **and verified**: stage with the same `_stage_match()` as the web form (no transcode), re-verify the staged copies, write the upload manifest. |
| `DELETE /api/submissions/<id>` | Abandon one. |

`/complete` is the only route that touches the pipeline, and it calls the
same functions the web form does. **No parallel ingest logic.**

Files land in `data/submissions/<id>/` (gitignored) while incomplete, and
move to `data/uploads/` and `data/media/` on completion, so the existing
archiving and pairing rules apply unchanged.

## Security

Today the app binds `127.0.0.1` and CLAUDE.md says it is "never meant to be
exposed beyond localhost". The phone needs it reachable, so:

- LAN binding is **opt-in**: `python webapp/app.py --lan`. Default unchanged.
- Pairing: the laptop displays a QR containing the LAN URL and a one-time
  code; the phone exchanges it for a long-lived device token.
- Every `/api/submissions*` call carries the token. Without `--lan`, these
  routes still work on localhost for tests.
- The token is per-device and revocable by deleting it on the laptop.

This is a real loosening of the current stance and should stay behind the
flag, documented as such.

## Idempotency

The pending-JSON filename is `date_opponent`, and today a re-submit
**silently overwrites** it. With retries in the picture that is a data-loss
path, so:

- The phone mints a UUID per submission and sends it on every attempt.
- The server records accepted keys; a repeat returns the existing
  submission rather than creating a second one.
- Chunk uploads are idempotent by `(submission, slot, range)`.

## Footage handling

**Crop the overlay for outcome judging.** SwingVision burns a court minimap
and a shot label (*"Topspin Backhand / 43 MPH"*) into the top-right, and
draws the ball trajectory over the court. The label restates the xlsx's own
`Stroke` and `Speed (MPH)` columns, so a model reading it is re-reading an
input rather than watching the rally — and it would make the `net_approach`
check circular, since that is inferred purely from a `Volley`/`Overhead`
stroke. `frames_for_point` crops that block before sending frames.

Worth stating plainly: the footage read is independent of **our
reconstruction heuristic**, which is the comparison that decides whether a
flag clears. It is *not* independent of SwingVision's tracking, since the
ball trail is also their interpretation. Two sources agreeing still means
something; it is not two unrelated observers.

**Transcode after upload** to 720p30 at ~2 Mbps — roughly 1.35 GB per match
instead of 11 GB. The verifier downscales to 1280×720 anyway, so nothing is
lost. The threshold where compression starts smearing a distant ball needs
testing on real footage before going lower.

## The new Overview

Intake moves to the phone, so the dashboard becomes the progress view:

- **Streak** — consecutive weeks containing at least one match
- **This week** — played, or days remaining
- **Form** — last five results
- **Personal bests** — first serve %, points won, aces
- **Trends** — the existing charts
- **Awaiting files** — submissions the phone has queued

One subtlety: a submitted match is a pending JSON, not a database row, so
the streak must count **submissions and finalized matches together**, keyed
on date + opponent so a match that is both does not count twice.

## Open questions

1. **Does a score appear in the overlay between points?** Unknown — the
   condensed export has no between-point footage to check. If it does, it
   is a candidate source for the known scoring discrepancy (the simulation
   produces 3 set-completions where the real match had 2). Check on the
   first full recording.
2. ~~How low can the transcode go?~~ **Measured 2026-11-14** on real
   footage. A 20s segment re-encoded to 720p30 extrapolates to:

   | Encode | 90 min | vs original |
   |---|---|---|
   | original 1080p59 | 11.12 GB | - |
   | **720p30 @ 2.0 Mbps** | **1.25 GB** | 8.9x smaller |
   | 720p30 @ 1.2 Mbps | 0.75 GB | 14.8x smaller |

   The ball stays clearly legible at both; the degradation lands on the
   foliage, not on anything we judge from - tennis footage compresses
   kindly because the ball, players and court lines are all high-contrast
   and large while the trees eating the bitrate are irrelevant. **2 Mbps is
   the default** (visually near-indistinguishable). 1.2 Mbps looks viable
   but was checked on one frame in good light, with the ball against dark
   trees and SwingVision's trail drawn on it - re-check on a full match
   before dropping to it.
3. **Does the phone-saved video carry the same `Video Time` origin** as the
   xlsx? Must be confirmed before trusting `check_alignment` on it — this
   is the assumption the whole footage check rests on. Cheap first check:
   compare the saved video's duration against the largest `Video Time` in
   the sheet (2190s for part 1 of the 2026-08-18 match).
4. **When the typed score and the reconstruction disagree, which goes into
   the `set` table?** The typed score is the better source, but the `point`
   rows are reconstructed, so storing a different scoreline leaves the two
   internally inconsistent. Surfacing the disagreement as an import note is
   clearly right; silently overriding either is clearly wrong. Decide at
   implementation time, with a real discrepancy in hand.

## Follow-on: practice notes

Separate from matches, and deliberately not part of the record. Unrecorded
hitting sessions should be capturable as free text on the phone — a date,
who with, and whatever is worth remembering — without producing a match row,
touching stats, or counting toward the streak. The existing Journal is
per-match (`match.pros/cons/notes`) and cannot hold a session that has no
match, so this is new. Build after Phase 1's tests land.

## Build order

Each phase is useful on its own and testable before the next begins.

1. **Submissions API + pairing** — server-side only, driven by tests. Ends
   with: a match can be created and completed over HTTP with a token.
2. **The PWA** — form, offline queue, sync, attach, chunked upload.
3. **Transcode + overlay crop** — the footage path, measured.
4. **The progress dashboard** — streak, form, bests, awaiting-files.

### What gets tested

- **Unit**: streak computation across week boundaries and gaps; idempotency
  key handling; chunk assembly including out-of-order and repeated chunks;
  metadata validation.
- **API**: pairing and rejection of unpaired requests; the full lifecycle;
  duplicate submission; an upload interrupted mid-chunk and resumed.
- **Behaviour** (`scripts/e2e_check.py`): the PWA at phone width — fill,
  submit offline, show queued, reconcile when reachable.
- **Footage**: that the cropped frame excludes the label region, asserted on
  a real frame rather than by construction.

## What is built (2026-11-27): pairing by QR, and the phone page

**On the laptop** - Overview's *Add a match from your phone* panel
(`frontend/src/components/PhoneCompanion.tsx`):

- *Pair a phone* mints a single-use code and shows it as text (`4821 0937`),
  with a live expiry countdown and a QR code. The QR is generated on the
  server by `webapp/qr.py` - a small pure-Python encoder (byte mode, level M,
  versions 1-10), so the code never goes to a third-party QR service and no
  package is added. `tests/webapp/test_qr.py` checks it with OpenCV's
  independent decoder, not against itself.
- The QR holds `http://<LAN address>:<port>/mobile#code=<code>`. The code is
  in the **fragment**, which browsers never send to a server, so it stays out
  of logs and Referer headers. When the computer has several addresses
  (Windows lists WSL/Hyper-V/VPN adapters), the default-route one is shown
  first and the others can be picked.
- It says plainly when `--lan` is off (with the command to run), and warns
  who else on the Wi-Fi can reach the server.
- *From your phone* lists submissions with byte progress and state
  (awaiting files / uploading / ready to process / staged / could not
  stage), with *Stage now* (the same function as `/complete`), *Review*
  (opens the review modal), *Drop/Clear*, and the paired phones with
  *Unpair*. Devices are listed by a hash of their token, never the token.

New routes, all **loopback-only** (`webapp/companion.py`): `POST
/api/companion/pairing`, `GET /api/companion`, `DELETE
/api/companion/devices/<id>`, `POST /api/companion/submissions/<id>/stage`,
`DELETE /api/companion/submissions/<id>`. A paired phone holds a token but
still cannot mint codes, list or revoke devices, or stage. `WebAppConfig.lan`
records whether the server was started with `--lan`.

**On the phone** - `/mobile`, built separately by `vite.mobile.config.ts`
into `frontend/dist/mobile/` (`npm run build` does both):

- Opens from the QR, shows the code, and pairs on one tap (the token is kept
  in localStorage). Without a camera, the 8-digit code can be typed.
- The web form's intake fields plus pros/cons/notes, with 16px inputs (no
  iOS zoom) and segmented controls. The server's `validate_metadata` is the
  validator: a refusal comes back as its own sentence on the form. What has
  been typed is kept as a draft across reloads.
- Picks the SwingVision export from Files and the video from the camera
  roll. A consent checkbox ("the other player agreed to being recorded")
  must be ticked before *Upload* is enabled.
- Uploads in 8 MB chunks. Before sending, it asks the server which byte
  ranges are missing and sends only those - so a dropped chunk, a phone that
  slept, and a page the browser discarded all resume the same way. Network
  failures retry with backoff (1s to 30s) and wake early on `online` or when
  the page is shown again. A discarded page asks for the same files again
  (checked by name and size) and carries on; the done screen says how much
  was already on the laptop. Then it calls `/complete` and shows how many
  points need review.

**Security, for merging with the LAN gate.** With an app-wide "non-loopback
requests need a paired token" gate, exactly `companion.is_public_path()` must
stay open: `/api/pair` and `/mobile`, `/mobile/...` (the page and its own
assets, which hold no data). The dashboard bundle under `/assets/` is *not*
needed by the phone and stays gated - that is why the phone page is a
separate build under its own prefix.

**Known limits, to check on a real phone:** iOS keeps a separate
localStorage for a page added to the home screen, so pair from the
home-screen icon if you use one. Screen wake lock needs HTTPS, so on the
plain-HTTP LAN address the page asks you to keep the screen on. iOS may
transcode a video picked from Photos (and change its size) before the page
gets it, which a resumed upload would see as a different file.

## Integrity: not one byte lost or altered (2026-12-02)

"Every byte position arrived" (the received ranges above) is not "every
byte is the one the phone sent". Three SHA-256 checks now stand between
the phone's file and a staged match (`webapp/integrity.py`,
`webapp/submissions.py`, the phone's `frontend/src/mobile/uploader.ts` and
`hashing.ts`):

| Check | Who computes what | On a mismatch |
|---|---|---|
| **Per chunk** | The phone sends each chunk's SHA-256 in `X-Chunk-SHA256`. The laptop spools the body (in memory up to 9 MB, on disk beyond), hashes it as it streams in, and writes it into the file only if the length and hash match. | 422 `chunk_mismatch`; nothing is written or recorded, so a damaged resend can never overwrite good bytes. The phone resends it (up to 5 times, then stops with an error naming the file). Counted on the slot as `chunks_rejected`. |
| **Whole file** | The phone hashes the file as it reads it for upload and declares the digest (`POST .../files/<slot>/sha256`). The laptop hashes the assembled file **from disk**, streamed, and compares. | 422 `file_mismatch`, kept on the slot as `verify_error`. The phone re-reads the file from the start and declares again (rules out its own stale state); if it still differs, it shows "<file> did not verify" and offers *Send <file> again* (`DELETE .../files/<slot>`, then a fresh upload of that file). |
| **Staged copy** | Staging copies each file into `data/uploads/` and `data/media/`. `VerifiedUpload.save()` fsyncs the copy, re-reads it from disk and compares it with the phone's digest; an export, once `archive_sources` has zipped it, has its zip member hashed once more. | 422 `staged_copy_mismatch`, the copy is deleted, the submission is marked failed with the reason, and nothing is staged. |

**`/complete` refuses** (409) a submission while any file is incomplete,
or has **no declared SHA-256** - an older phone page that predates this
sends none, and "no data lost" cannot be shown without one (reloading the
phone page fixes it; bytes already on the laptop are kept). A declared but
not-yet-checked file is checked by `/complete` itself. The per-chunk hash
is optional (an old client's chunks are stored), because the whole-file
gate catches any damage anyway - just later, at the cost of a whole-file
resend. The laptop's *Stage now* goes through the same gate, and a second
`/complete` while one is still running is refused (409) rather than
copying over it.

**Why the phone hashes while uploading, not in a pass before.** The
upload already reads the file front to back, so the same read feeds a
running SHA-256 (hash-wasm, MIT, bundled: the LAN page is plain HTTP, so
`crypto.subtle` is unavailable). A separate pass would read 10 GB with
nothing being sent, and iOS suspends a locked or backgrounded page, so it
would need resuming too. One read, one thing to resume.

**Resume.** The hasher's state (hash-wasm `save()`, a few hundred bytes)
is stored in localStorage after every chunk, keyed by submission, slot,
name and size. A reloaded page loads it and carries on hashing from that
offset; if the state is missing, or the laptop is missing bytes before
that offset, the phone re-reads the file from the start - bytes the
laptop already holds are hashed but not sent again. The laptop never
keeps hash state: its digest is always computed from the assembled file
on disk, so a restart in the middle cannot affect it. A file is skipped on
resume only when the laptop reports it **verified**, not merely complete.

**What is recorded.** Each slot carries `client_sha256`, `server_sha256`,
`verified`, `verified_at`, `verify_error`, `chunks_hashed` and
`chunks_rejected` (in `submission.json` and over the API). Staging writes
an **upload manifest** - format `rally-ai/upload-manifest` v1: per file the
byte count, `phone_sha256`, `server_sha256`, `staged_sha256` (and
`archived_sha256` for an export), the chunk counts and where the verified
copy lives - to `data/media/<match>.upload-manifest.json` (beside the
match's footage folder, not in it, so Film Review's listing is unchanged)
and onto the submission record. The phone's done screen shows
"verified: <first 12 hex>, N bytes" per file from that manifest; the
laptop's inbox shows each file's state (verified / did not verify / not
all bytes yet / no checksum from the phone).

**No compression or transcoding on this path.** The original file's
bytes are what is sent, hashed and stored - zipping H.264 was measured at
-0.0% savings and re-encoding is lossy, and either would make "the same
bytes" uncheckable. The one exception is the small `.xlsx` export, which
`archive_sources` deflates losslessly after staging; its zip member is
hashed against the phone's digest, so it is proven exact too. The
transcode in "Footage handling" above is still not built; if it ever is,
it must produce a separate derived file and leave the verified original
in place.

**Soak test:** `python scripts/companion_soak.py [--size-mb N | --size-gb 9]`
drives the real app in-process (Flask test client: real routes, store and
disk, no socket) with out-of-order, duplicate, cut-off and resumed chunks,
a server restart and one damaged chunk, then checks the assembled, staged
and manifest hashes against the source. Measured 2026-12-02 at 300 MB
(8 MB chunks): passed; whole-file verify 1.5 s, staging with copy
re-verification 2.8 s - roughly 45 s and 90 s for a 9 GB recording on the
same disk. It needs ~3x the size free in `--workdir` (temp by default,
refused inside the repo).

**Still to check on a real iPhone:** WebAssembly SHA-256 speed (the
upload reads at Wi-Fi speed, so hashing should not be the bottleneck, but
it is unmeasured on a phone); that a file picked from Photos reads the same
bytes on a second pick after a reload (if iOS re-exports it differently,
the whole-file check will say so by name rather than pass it); and that
localStorage survives a long screen lock.
