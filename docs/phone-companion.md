# Phone companion — architecture

Status (2026-12-09): **phase 1 built** (pairing store, token-gated
submissions API with resumable chunked uploads, `--lan`, `_stage_match()`
shared with the web form) and **the pairing + upload half of phase 2
built** - see "What is built" at the end - with byte-for-byte integrity
checks, a limit on wrong pairing codes, per-phone submission ownership and,
since 2026-12-09, a match sent as a video alone for the laptop to track
(*Video only*, below). Fixes of 2026-12-10, from a review of this path: a
phone unpaired on the laptop keeps its upload when it pairs again
(*Unpairing*), nothing may change or remove a submission while it stages
(the 409 table), one Start is one tracking run, and the dashboard's track
form no longer overwrites a video waiting from the phone (*Video only*).
Owner's decisions of 2026-12-10, built 2026-12-11: every route that starts,
resumes or dismisses a tracking job is laptop-only (*Security*); a second
match against the same opponent on the same day is a distinct match, also
on the track form; a tracking job reserves its staged name until it stages
(*Idempotency*); and the re-pair reclaim is confirmed, reviewed as an
attacker would (*Unpairing*). Checked in Chromium and WebKit at phone width on the
laptop (*Tested in WebKit*, below), never on a real iPhone. Not built: the
offline metadata-only queue as a separate step, transcode/overlay crop
(phase 3), the progress dashboard and streak (phase 4). Written 2026-11-14.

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
| What counts as a match | A recorded match: a SwingVision export, or (since 2026-12-09) a single video for Rally AI's own tracker | "A match doesn't count unless it can be logged." Unrecorded play is practice or hitting with friends, which belongs in notes rather than the record. A video with no export is tracked on the laptop - see *Video only*, below. |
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
| `staged` | server | Files complete, `ingest()` ran, a pending JSON exists. For a video with no export: the video is saved and registered for tracking (`staged_summary.tracking`); the pending JSON appears when the tracker finishes. |
| `failed` | both | Something went wrong; the reason is kept and it can be retried. |

**Metadata syncs as soon as the laptop is reachable, ahead of the files.**
That is what lets the dashboard say *"Match vs Alex on 14 Nov — awaiting
files"* without the laptop having to interrogate the phone. The files then
attach to a record the server already knows about.

## API surface

The phone's routes. All but `/api/pair` need a paired token; over `--lan`
every other route needs one too (see Security, below).

| Route | Purpose |
|---|---|
| `POST /api/pair` | Exchange a short-lived pairing code for a device token. |
| `POST /api/submissions` | Create from metadata. Carries a client-generated idempotency key. |
| `GET /api/submissions` | List; drives phone reconciliation. A phone sees only its own submissions; the laptop sees all (see Security). |
| `PUT /api/submissions/<id>/files/<slot>` | Upload a chunk (`Content-Range`, `X-Chunk-SHA256`). Re-sending a chunk is a no-op; a damaged one is refused (422). |
| `POST /api/submissions/<id>/files/<slot>/sha256` | Declare the whole file's SHA-256; the laptop hashes its copy and answers verified (200), not complete yet (202) or mismatch (422). |
| `DELETE /api/submissions/<id>/files/<slot>` | Drop one file so it is sent again from zero (after a mismatch). |
| `POST /api/submissions/<id>/complete` | Every file present **and verified**: stage with the same `_stage_match()` as the web form (no transcode), re-verify the staged copies, write the upload manifest. With no export and exactly one video: register it for tracking through the dashboard form's own `_register_tracking()` instead (see *Video only*). |
| `DELETE /api/submissions/<id>` | Abandon one. |

While `/complete` is staging a submission, every other non-GET route on it
(chunks, the SHA-256 declaration, dropping a file, `DELETE`) answers 409
with `"staging": "in_progress"`, and so does the laptop's *Drop*
(`require_paired_device`, `_changing_while_staging_response`,
`webapp/api.py`; `companion_drop`, `webapp/companion.py`). Staging reads
the files for minutes; a delete under it used to leave a half-removed
folder.

`/complete` is the only route that touches the pipeline, and it calls the
same functions the web form does. **No parallel ingest logic.**

Files land in `data/submissions/<id>/` (gitignored) while incomplete, and
move to `data/uploads/` and `data/media/` on completion, so the existing
archiving and pairing rules apply unchanged.

## Security

Checked against the code on 2026-12-09 (not against a running server).
The app binds `127.0.0.1` by default; `python webapp/app.py --lan` is the
opt-in that lets other machines on the network reach it. Three rules
decide who may call what:

1. **Requests from the laptop itself** (loopback) reach every route with
   no token, **except `/api/submissions*`**, which needs a paired token even
   from the laptop. `webapp/app.py`, `only_the_laptop_or_a_paired_device`,
   lets through any `request.remote_addr` in its `_LOOPBACK` set
   (`127.0.0.1`, `::1`, `localhost`, and a missing address); a second gate,
   `require_paired_device` (`webapp/api.py`, an `@api.before_request`),
   then answers 401 to any `/api/submissions*` request without a paired
   `Bearer` token, loopback included (asserted by
   `tests/webapp/test_submissions.py::test_submissions_reject_an_unpaired_request`).
2. **An unpaired device** reaches only `companion.is_public_path()`
   (`webapp/companion.py`): `POST`/`DELETE /api/pair` and `/mobile`,
   `/mobile/...` (the phone page and its own assets, which hold no data).
   Everything else answers 401. The dashboard bundle under `/assets/` stays
   gated, which is why the phone page is a separate build under its own
   prefix.
3. **A paired device** - any request carrying `Authorization: Bearer
   <token>` for a token in the pairing store - passes the same gate on
   **every** route. The gate checks only that the token is paired, not
   which route is being called. Measured live on a paired phone over
   `--lan`: `/`, `/api/overview`, `/api/pending/<file>`,
   `/media/<match>/<clip>`, `/api/matches` and `/report/1` answered 200,
   and `POST /api/pending/<file>/finalize` reached its handler.

**What a paired token can reach**, so nobody reads "the phone can only
upload" into it. Everything registered by `create_app` (`webapp/app.py`),
including:

| What | Routes | Code |
|---|---|---|
| The dashboard and its data | `/`, `/assets/...`, `GET /api/overview`, `GET /api/matches`, `GET /api/matches/<id>`, stats, placement, landscape, shot embeddings | `webapp/app.py` `index`; `webapp/api.py` |
| Match footage and reports | `GET /media/<path>` (every clip under `data/media/`), `GET /api/matches/<id>/media`, `GET /api/matches/<id>/video` (a tracked match's own recording, wherever it was tracked from), `GET /report/<id>` | `webapp/api.py` `register_media_route`; `webapp/app.py` `view_report` |
| Staged matches and their review | `GET /api/pending`, `GET /api/pending/<file>`, `POST .../confirm-point`, `GET`/`POST .../games`, `.../points/<n>/replay`, `GET`/`POST /api/pending/<file>/shots/<n>` (corrections) | `webapp/api.py`; `webapp/benchmark_api.py` |
| Loading a match into the database | `POST /api/pending/<file>/finalize` | `webapp/api.py` `finalize` |
| Writing to a finalized match | `PUT /api/matches/<id>/journal` | `webapp/api.py` |
| Routes that can spend API credit | `POST /api/matches/<id>/coach` and `POST /api/pending/<file>/suggest` (both build `get_anthropic_client()`); `POST /api/pending/<file>/footage` (`get_footage_client()`: the Claude Code subscription by default, the paid API when `RALLY_AI_FOOTAGE_BACKEND=api`) | `webapp/api.py`; `scripts/client.py` |
| Long jobs on the laptop | `POST /api/matches/<id>/highlights` (rendering), `POST /api/setup-check` (tracking jobs are laptop-only: see below) | `webapp/output_routes.py`; `webapp/setup_check.py` |
| Uploading and exporting | `POST /api/import`, `/api/submissions*`, `GET /api/matches/<id>/export`, `GET /api/pending/<file>/export`, the label tool's `/api/label/...` | `webapp/api.py`; `webapp/output_routes.py`; `webapp/benchmark_api.py` |

**What a paired token cannot reach:** `/api/companion/*` - minting pairing
codes, the inbox and device list, revoking another device, *Stage now* and
*Drop* - and every route that starts, resumes or dismisses a tracking
job: `POST /api/track` (the dashboard's track form, which starts at once),
`POST /api/tracking/<file>/start` (starting a job sent from the phone),
`POST /api/tracking/<file>/resume` and `DELETE /api/tracking/<file>`
(owner's decision, 2026-12-10: hours of CPU are committed, and a job's
reserved name released, only by someone at the laptop). Each of these
routes is wrapped in `companion.laptop_only`, which answers 403 to any
request not from loopback, token or not (`webapp/companion.py`,
`register_companion_routes`; `start_tracking`, `tracking_start`,
`tracking_resume`, `tracking_dismiss`, `webapp/api.py`; tested in
`tests/webapp/test_tracking.py` and `test_video_only.py`). The phone page
calls none of them: a phone's video reaches a job only through its own
submission's `/complete`, which *prepares* the job (state "ready") and
never starts it; if that `/complete` fails part-way it removes the job it
just prepared (`_undo_tracking_registration`), which is the call's own
rollback, not a dismiss a phone can ask for. `GET /api/tracking` and
`GET /api/tracking/<file>` (reading job status) stay reachable with a
paired token, like the rest of the dashboard's data. A phone also cannot
revoke another phone's token: `DELETE /api/pair` takes a token in the body
only from loopback (`webapp/api.py`, `unpair`).

**Unpairing.** A token is per device and lasts until it is revoked, from
either end:

- *On the laptop:* Overview's *Add a match from your phone* panel lists the
  paired phones, each with an **Unpair** button
  (`frontend/src/components/PhoneCompanion.tsx`), which calls `DELETE
  /api/companion/devices/<id>` (loopback only). Devices are listed by a hash
  of their token, never the token. From the laptop, `DELETE /api/pair` with
  `{"token": ...}` in the body also revokes any device.
- *On the phone:* the header's **unpair** control
  (`frontend/src/mobile/MobileApp.tsx`) calls `DELETE /api/pair` with the
  phone's own token and forgets it locally - a fresh start: it keeps no
  token to name when it pairs again, so an upload in progress is no longer
  its own (send it again; drop the old one on the laptop). Since
  2026-12-11 the laptop also remembers nothing for a token revoked this
  way (`PairingStore.revoke(remember_owner=False)`), so even a copy of
  that token cannot claim the uploads later.
- *A phone unpaired on the laptop* notices on its next call (401) and asks
  to be paired again - mid-upload with "This phone was unpaired on the
  laptop. Pair it again - the upload will carry on." It keeps the refused
  token as `previousToken` (localStorage, `frontend/src/mobile/storage.ts`)
  only until it pairs again.
- *Pairing again:* a phone that pairs again sends the token it holds, or
  the refused `previousToken`, as `replaces` (`PairingStore.redeem`,
  `webapp/pairing.py`; `POST /api/pair`, `webapp/api.py`). A token still
  paired is revoked in the same write that adds the new one, so one phone
  is one entry on the laptop, and the new token keeps the old one's owner
  id. For a token the laptop already revoked, `revoke` remembered its
  owner id against the token's SHA-256 (never the token; newest 50 kept,
  `_REVOKED_KEPT`), and `_take_revoked_owner` hands it on **once**, to the
  first pairing that names that token. So the phone's upload is its own
  again and carries on: at once if the page still holds the files,
  otherwise from the resume screen, which asks for the same files. The
  revoked token itself still opens nothing, a token never issued inherits
  nothing, and pairing still needs a fresh code from the laptop
  (`tests/webapp/test_pairing_review.py`).
- *The reclaim, as an attacker sees it* (owner-confirmed 2026-12-10,
  reviewed 2026-12-11). To claim a revoked phone's uploads a device must
  (1) redeem a live pairing code from the laptop - limited like any other
  pairing (*Guessing a pairing code*) - and (2) name that phone's old
  token, a 256-bit secret the laptop never stores (only its SHA-256) and
  never shows. So a device that never held the token cannot claim them: a
  token never issued, or one differing in one character, inherits nothing.
  A wrong, used, expired or rate-limited code does not use the claim up
  (the code is checked first). The claim is single use - the first pairing
  that names the token takes the owner id and the entry is removed; a
  second pairing naming it gets a fresh, empty owner - and the old token
  stays dead (401 on every route) before and after, also when named as the
  `Bearer` header of a new pairing. Only a revoke *on the laptop* (the
  Overview's Unpair, or `DELETE /api/pair` with the token in the body from
  loopback) is remembered; a phone's own unpair is not. Remembered owners
  have no time limit; the newest 50 are kept. **What it does not protect
  against:** a lost phone, revoked on the laptop, still holds its old token
  in localStorage; whoever has it and also gets a live code from the
  laptop gets that phone's uploads back with it (its own submissions only,
  which a paired token's wider reach - above - already exceeds). Tested in
  `tests/webapp/test_pairing_review.py` (12 tests).

**Guessing a pairing code.** The dev server is threaded (`Flask.run()` has
defaulted to `threaded=True` since Flask 1.0, and `webapp/app.py` does not
pass `threaded=False`). A code is 8 random digits (`secrets.randbelow`,
`_CODE_DIGITS`, `webapp/pairing.py`), single use (redeeming pops it), and
lives `WebAppConfig.pairing_code_ttl_seconds` (300 s by default); minting a
new code does not expire older live ones. Each guess therefore hits with
probability (live codes) / 10^8.

*Before the limit (measured 2026-12-09, threaded dev server on loopback,
load from a separate process, wrong codes only):* about 50 answers a
second from one connection at a time and 110-130 a second with 8-32 in
parallel on an idle laptop; 10 / 13 / 19 a second (1 / 8 / 32 in parallel)
in a second run while the shared laptop was also running the test suite.
At the idle peak that is about 39,000 guesses in one code's 300 s life -
**about 1 in 2,600 per live code**, with nothing stopping it. Over Wi-Fi it
can only be slower; the LAN rate itself was not measured.

*The limit* (`PairingLimits`, `_GuessLimiter`, `PairingStore.redeem`'s
`address`, `webapp/pairing.py`; `POST /api/pair`, `webapp/api.py`):

| Limit | Default | Why this number |
|---|---|---|
| Wrong codes per address in the window | 5 | A person mistyping needs 1-2; 5 leaves room for a misread digit or two. An IPv6 address counts by its /64, since a phone rotates privacy addresses inside one. |
| Wrong codes from all addresses together in the window | 20 | Bounds a device that changes address. Four times the per-address budget, so **one device alone can never trigger it**. |
| Window | 300 s, and never shorter than the code lifetime | One live code can then be guessed at most 20 times however long it lives. |

So the odds per minted code fall from about 1 in 2,600 to **at most 20 in
10^8 = 1 in 5,000,000** (with k codes live at once, k times that per
guess). Details that keep it from getting in the owner's way:

- A correct code on the first try is never affected; an address that pairs
  successfully has its wrong guesses forgiven (they were the owner's).
- The guess is counted before the code is checked, under one lock, so
  parallel guesses cannot overrun the budget; a refused guess is not
  counted and does not spend a right code.
- Requests from the laptop itself (loopback) are never counted or limited.
- **Minting a new code on the laptop lifts the network-wide lockout** (not an
  address's own), so a guessing device cannot keep the owner from pairing:
  make a new code and scan it.
- Counts live in memory, per state file: a restart (the owner's own act)
  clears them, and a guesser cannot turn wrong guesses into disk writes.
  Measured on the monotonic clock, so changing the laptop's clock neither
  lifts nor stretches a lockout.

A refused guess answers **429** with `Retry-After` and
`{"error": <a sentence for the phone>, "pairing": "locked",
"retry_after_seconds": N}`. The sentence differs for the two cases: "Too
many wrong codes from this phone. Wait N minutes, then try again with the
code on the laptop." or "Too many wrong pairing codes have been tried on
this network. Make a new code on the laptop and use it, or wait N
minutes." A wrong, used or expired code still answers 401 alike, now with
the configured lifetime in its sentence and `code_ttl_seconds` in the body.

**Known limit, stated on purpose:** an attacker holding many addresses on
the same network (at least five fresh ones per new code) could spend the
network-wide budget again right after each new code, before the owner's
phone redeems it. Per-address counts survive a new code, so this needs a
steady supply of unused addresses; if it happens, the remedy is to stop
`--lan` on that network. Tested in `tests/webapp/test_phone_security.py`.

**Open owner decision:** whether a paired token should be narrowed to the
phone's own routes (`/api/submissions*`, `/api/pair`) instead of reaching
every route as it does today. Not decided here; until it is, treat pairing
a phone as giving it the same access as the laptop's own browser, minus
`/api/companion/*`, and pair only phones you would hand the laptop to.

**Each phone sees only its own submissions.** `GET /api/submissions`
lists, and every `/api/submissions/<id>/...` route (chunk upload, SHA-256
declaration, dropping a file, `/complete`, `DELETE`) accepts, only the
submissions created by the calling device; the laptop (loopback) still
sees and acts on all of them, and `/api/companion/*`'s inbox is unchanged.
Ownership is recorded in `pairing.json`'s `submission_owners`
(`PairingStore.claim_submission`, `submission_owner`, `forget_submission`)
against an owner id held on the device record, which survives pairing
again with `replaces` - also after the laptop revoked the token (see
*Unpairing*) - so a re-paired phone keeps its uploads. One check in
`require_paired_device` (`webapp/api.py`) covers every route with a
`submission_id`, present and future; another phone's submission answers
exactly as an unknown id does (404 "Unknown submission."), so its existence
is not revealed. `POST /api/submissions` with an idempotency key already
owned by another device answers 409 and returns nothing of it. A
submission made before ownership was recorded belongs to the laptop alone
until the phone that holds its idempotency key (its own random UUID) sends
it again. Deleting a submission, from the phone or the laptop's *Drop*,
forgets its owner. This narrows `/api/submissions*` only; the wider
question above (what else a paired token reaches) is still open.

One detail of the gate, stated rather than changed: `app.py`'s `_LOOPBACK`
also trusts a request with no remote address (`None`), while
`companion.py`'s `_LOOPBACK` deliberately does not. A real socket always
supplies an address, so this matters only to in-process callers such as
the Flask test client.

## Idempotency

Retries from the phone cannot create a second match or reset a review:

- **Submissions.** The phone mints a UUID per submission and sends it as
  `idempotency_key` on every attempt; `SubmissionStore.create`
  (`webapp/submissions.py`) returns the existing submission for a key it
  has already accepted, untouched.
- **Chunks.** Re-sending a chunk the laptop already holds is a no-op
  (`PUT /api/submissions/<id>/files/<slot>`, `webapp/api.py`).
- **`/complete`.** A submission that is already staged answers as the first
  call did without staging again, and a second `/complete` while one is
  running is refused (409) (`complete_submission`, `webapp/api.py`).
- **The staged filename.** `review.allocate_pending_name`
  (`src/swingvision_import/review.py`) reuses `<date>_<opponent>.json`
  only for a re-staging of the *same exports*; a different match against
  the same opponent on the same day gets a suffix
  (`<date>_<opponent>_2.json`) instead of replacing the first. A video is
  identified the same way, by its file name (the tracker's staged record
  names the video it read).
- **A tracking job's name is reserved** (owner's decision, 2026-12-10). A
  job is keyed on the staged name its match will have, from the moment it
  is registered - the dashboard's track form, or a phone's video-only
  `/complete` - until the tracker stages it hours later.
  `allocate_pending_name` reads the job records in
  `<pending_dir>/tracking_work/*.job.json` (`review.reserved_by_tracking_job`)
  and skips a name held by a job for a different video, so an export
  imported for the same date and opponent meanwhile, or another video's
  job, gets the next suffix, and the tracker, which allocates its own name
  only when it stages, lands on the name its job reserved. Nothing new is
  stored: the reservation is read from the job records the web app already
  keeps, so it survives a restart, and dismissing a job releases the name.
  A job record that cannot be read, or names no video, reserves nothing
  (taken rather than orphaned, like an unreadable staged file).
- **A second match that day is a distinct match.** Two different videos
  against one opponent on one day - from the track form, the phone, or
  both - are two matches, each with its own staged name and its own media
  folder (`media/<staged stem>/`). What is still refused: the track form
  over a video *waiting from the phone* (same file name; its copy is
  verified against the phone's SHA-256 and its journal kept with the job),
  any second registration of a video whose job is running or staged, a
  phone registering the same video twice, and a second run while any run
  goes (one at a time). Sending the identical job again (same file name,
  date and opponent) never makes a `_2`: running or waiting it is refused,
  staged it points at the review, and stopped (failed or interrupted) the
  form runs the same job again from its checkpoints.
- **A match under review.** Re-staging the same exports lands on its own
  file, so `SwingVisionImportPipeline.guard_overwrite`
  (`src/swingvision_import/pipeline.py`, called from `_stage_match` in
  `webapp/api.py`) refuses it when that file carries a person's
  confirmations or is already loaded into the database
  (`review.ReviewInProgressError`). The check runs before `_stage_match`
  saves anything into `data/uploads/` or `data/media/`. The web form
  answers 409 and offers `replace_reviewed`, which overrides confirmations
  but never a loaded match (`POST /api/import`). A phone submission carries
  no such override (`validate_metadata` does not accept it), so its
  `/complete` marks the submission failed with the reason and answers 400.
  On the phone path the refusal comes *after* the chunks were uploaded:
  they are already in the submission store (`webapp/submissions.py`), but
  nothing from that submission is staged into `data/uploads/` or
  `data/media/` (`_complete_submission`, `webapp/api.py`).

## Score, format, busy and full-disk answers, repeated exports

Checked against the code on 2026-12-09 (`webapp/submissions.py`,
`webapp/api.py`, `frontend/src/mobile/*`), through the Flask test client
in `tests/webapp/test_submissions.py`, not on a real phone.

**Final score and No-ad scoring on the phone.** The phone's form
(`frontend/src/mobile/MatchForm.tsx`) has a *Final score, if you know it*
field (`final_score`, typed with your games first, e.g. `7-6(2), 6-2`) and
a *No-ad scoring* box (`no_ad`). Both are sent as metadata with `POST
/api/submissions` and are optional. `validate_metadata`
(`webapp/submissions.py`) keeps the score as typed (trimmed) and `no_ad`
as `True` only when ticked; at `/complete`, `_stage_match`
(`webapp/api.py`) passes the score to `ingest()` as `final_score` - the
score the laptop's Games & sets review step checks the games against -
and `_parse_match_overrides` turns `no_ad` into `ad_scoring=False`,
exactly as for the web form's own fields.

**An unreadable or contradicting score is refused (400) at creation,**
while the phone still holds the form. `validate_metadata` calls
`check_final_score` (`webapp/submissions.py`), the one rule every intake
front door shares, which refuses a score that:

- `tracking.rules.parse_score` cannot read (e.g. "won easily");
- has more than three sets (`MAX_SETS`; a deciding match tiebreak counts as
  the third);
- gives the other side more *finished* sets than the side the result (W/L)
  says won. Equal counts, such as a match stopped early, are allowed; a set
  that did not finish counts for nobody (`_set_won_by_me`).

The refusal is `{"error": "Final score: <sentence>"}` with status 400 from
`POST /api/submissions` (`create_submission`). A `final_score` that is not
text, or a `no_ad` that is not a yes/no answer, is also a 400. The phone
then returns to the form, nothing created, and shows the laptop's sentence
(`MobileApp.tsx`). The web form runs the same `check_final_score` in
`_stage_match` before any upload is saved, so `POST /api/import` answers
400 with the same sentence.

**A retired or stopped match: leave the final score blank.** When the
result contradicts the finished sets (lost while ahead, or won by
retirement while behind), the refusal ends with the same hint on both
front doors (`_STOPPED_EARLY_HINT`, `webapp/submissions.py`): "If the
match was retired or stopped early, leave the final score blank - it is
optional, and the match can be sent without it." It only names what is
already allowed; nothing about the check changes.

**A file that is not a SwingVision export is refused at `/complete`.**
`SwingVisionParser.parse` raises `UnreadableExportError`
(`src/swingvision_import/parse.py`) when the file cannot be opened as a
spreadsheet or lacks an expected sheet or header row - picking the wrong
file is easy at the court. `complete_submission` marks the submission
failed and answers 400 with `{"error": "<name> isn't a SwingVision .xlsx
export: <reason>.", "export": "unreadable"}`; `POST /api/import` gives
the web form the same body. The phone reads the `export` field, not the
words: since sending the same bytes again would fail the same way, it
shows the sentence, says "Sending it again won't help", hides *Try again*
and *Send ... again*, and offers only *Start over*, which drops the upload
on the laptop without asking first and goes back to the form
(`MobileApp.tsx`, `discard(false)`). Not tried on a real phone.

**Two 409s the phone tells apart by a field, not by the words:**

| Body field | Route | Meaning | What the phone does |
|---|---|---|---|
| `"disk": "insufficient"` | `PUT /api/submissions/<id>/files/<slot>` (checked on a new slot's first chunk, and on any chunk whose write finds the disk full) and `POST /api/submissions/<id>/complete` (before staging) | `SubmissionStore.check_free_space` (`webapp/submissions.py`) found less free space than twice the declared file sizes (once for a wall-practice video, which is moved, not copied) plus a 1 GB margin (`DISK_MARGIN_BYTES`), minus bytes already received - and, when a new file is admitted, plus what every other upload still coming needs (not one staged, failed, or with no bytes for 24 hours - `RESERVE_QUIET_HOURS`), so two uploads at once cannot both count on the same space (not at `/complete`, where a finished upload is not held up by one still coming). A chunk whose write hits a full disk later (ENOSPC) answers the same, records nothing, and the upload carries on from there once space is freed. The error says how many GB are needed and free. Nothing was written; at `/complete` the submission is left as it was, not marked failed, so it can be sent again once space is freed. | Not retried as a network wait (`isRetryable` retries only network errors and 5xx - which is why this is a 409, not a 507). A chunk refusal stops the upload and shows the sentence. At `/complete` it is handled like the other non-staging 409s: the phone re-checks missing bytes and asks again at most twice more, then shows the sentence. |
| `"staging": "in_progress"` | `POST /api/submissions/<id>/complete`; since 2026-12-10 also every other change to a submission while it stages (chunk, SHA-256, file reset, `DELETE`) and the laptop's *Drop* | Another staging of the same submission (or the same match) is already running on the laptop (an earlier request the phone timed out on, or *Stage now* on the laptop); `complete_submission` refuses a second rather than copying over the first, and the other routes refuse to change or remove what is being staged. | `completeWhenFree` (`frontend/src/mobile/client.ts`) shows "Still staging on the laptop" and asks again with backoff - 2 s, 4 s, 8 s, 16 s, then every 30 s - for as long as it takes, waking early when the network returns or the page is shown again. Asking `/complete` again (not just polling) means the wait ends with the staged match and its flags, or with the real reason if the other staging failed. `isAlreadyStaging` reads the field first and matches the words only for a laptop too old to send it. *Start over* (on the resume or sending screen) waits for the laptop's answer to its `DELETE`: on this 409 the phone keeps the upload and says "The laptop is already staging this match, so it can't be removed from this phone now. Check the laptop: once staging finishes the match is under "Staged, not yet loaded", and can be removed there." (`discard`, `MobileApp.tsx`; the buttons are disabled while the `DELETE` is in flight). Any other failure of that `DELETE` is still best effort. |

**The same export uploaded twice.** A typo in the date or opponent on the
phone would stage the same SwingVision export again under another name,
silently. After a successful `POST /api/submissions/<id>/complete`,
`_same_export_notes` (`webapp/api.py`) compares this upload's export
`phone_sha256` with the upload manifests already in `data/media/`
(`*.upload-manifest.json`) and adds **one** note to `upload_notes`
naming every match still staged with byte-for-byte the same export: with
one earlier match, "<slot> is the same export, byte for byte, as the one
already staged as <file>. If both are meant to be the same match, the date
or opponent may have been mistyped on the phone - check before finalizing
either one."; with several, one sentence listing them by slot and name
order ("... as the 3 already staged as a, b and c. That is 3 earlier
matches. ...") and giving the advice once, so the same export uploaded
eight times does not become seven repeated notes. It is informational and
never blocks staging; an unreadable manifest is skipped and logged. Only
phone uploads write manifests, so an export staged through the web form is
not compared.

**Not verified:** none of this has been tried on a real phone, a real full
disk or a real 10 GB staging; the backoff timings are read from the code
and its unit tests.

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
  (Windows lists WSL/Hyper-V/VPN adapters), a home Wi-Fi 192.168.x.x
  address is shown first if there is one, otherwise the default-route one;
  the others can be picked (see *Phone can't connect* below).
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
  roll. Several exports are one interrupted recording, paired with their
  footage by filename (`webapp/uploads.part_key`, the same rule as
  `frontend/src/partKey.ts`, both tested against
  `tests/webapp/part_key_cases.json`); letters of every script count, so
  `セット一.xlsx` pairs with `セット一.MOV`. A name the laptop cannot store
  as typed (nothing ASCII in it) is sent as `file-N` plus its extension,
  with one N per part, numbered in the laptop's own sort of the original
  names (`files.slotNames`), so the parts still pair and keep their order.
  A consent checkbox ("the other player agreed to being recorded")
  must be ticked before *Upload* is enabled. The tick travels in the
  submission's metadata (`recording_consent`, submission record only - no
  schema change) and **the laptop checks it**: `/complete` and *Stage now*
  answer 409 `consent: "missing"` without it, in words saying to tick the box
  on the phone. An upload already sent by an older phone page is not
  stranded: the phone shows the box with *Confirm*, which posts
  `POST /api/submissions/<id>/consent` (the owning phone only; a yes only;
  not once staged) and completes - nothing is sent again.
- Uploads in 8 MB chunks. Before sending, it asks the server which byte
  ranges are missing and sends only those - so a dropped chunk, a phone that
  slept, and a page the browser discarded all resume the same way. Network
  failures retry with backoff (1s to 30s) and wake early on `online` or when
  the page is shown again. A discarded page asks for the same files again
  (checked by name and size) and carries on; the done screen says how much
  was already on the laptop. Then it calls `/complete` and shows how many
  points need review.

**Security.** The app-wide gate is built (`webapp/app.py`): only
`companion.is_public_path()` is open to an unpaired device, and a paired
token reaches every other route except `/api/companion/*`. See Security,
above, for the full list.

**Known limits, to check on a real phone:** iOS keeps a separate
localStorage for a page added to the home screen, so pair from the
home-screen icon if you use one. Screen wake lock needs HTTPS, so on the
plain-HTTP LAN address the page cannot hold the screen on; when it holds
none, the sending screen says to set Auto-Lock to Never for the upload
(a locked phone pauses it). The laptop's inbox says when an upload has
had no bytes for two minutes or more. A chunk the laptop refuses before
reading it (unpaired, over the cap, no room) is read to the end before the
answer goes back (`app.py` `read_a_phone_chunk_before_answering`): answered
early, the connection closed under a body still arriving and the phone saw
"connection aborted", never the reason. iOS may
transcode a video picked from Photos (and change its size) before the page
gets it, which a resumed upload would see as a different file.

## Video only: the phone sends, the laptop tracks (2026-12-09)

The match-day rehearsal found the phone could not send a match without an export
(three places refused it). Now it can, through the **same path as the dashboard's
"No export - track the video" form**, with no parallel logic:

- **Phone form** (`frontend/src/mobile/MatchForm.tsx`): with no export attached, a
  *For the tracker* box asks for the player's name (`host_name`), starting end
  (`host_starts`: near = camera end, far) and both hands (`host_hand`,
  `guest_hand`). The final score, no-ad box, who served first and what the player
  wore are the existing fields. Refused on the phone before upload: no video, more
  than one video, an empty video, no name, no starting end. The consent box still
  applies.
- **Create** (`POST /api/submissions`): `validate_metadata` keeps the new fields
  (choices checked against fixed lists). When the tracker's answers are present, the
  dashboard form's own validator `_parse_track_fields` runs on them at once, while
  the phone still holds the form (e.g. your name equal to the opponent's -> 400).
- **Complete** (`_complete_submission`): no export and exactly one video -> the
  tracker's answers are validated, the file verified as for any upload, then
  `_register_tracking(..., start_now=False, prepared_by="phone")` - the function
  behind `POST /api/track` - saves the video to `data/media/<staged stem>/`
  (`<date>_<opponent>/` for the day's first match against that opponent,
  `<date>_<opponent>_2/` for a second; the copy re-read and matched to the phone's SHA-256 by `VerifiedUpload`), and
  `TrackingJobs.prepare` writes a job record in state **`ready`**. An upload manifest
  is written as for an export. The submission is marked `staged` (its chunks are
  deleted only after that), with `json_filename` naming the file the tracker will stage, and the
  answer carries `tracking: {json_filename, state, video, loaded_match_id}`; a
  repeated `/complete` reports the job's *current* state. Two videos and no export:
  409. Missing answers: 400 with the sentence. The same video already registered or
  staged: 409. A *different* video against the same opponent that day is a
  distinct match under the next suffixed name, even while the first waits
  (*Idempotency*, above). The laptop inbox's *Stage now* (here *Send to tracking*) is the same
  function. **All or nothing** (`_undo_tracking_registration`): if anything fails
  once the job is prepared - the manifest write on a full disk, a staged copy that
  no longer verifies, marking the submission staged - the job and the copy this
  call saved are removed again before the submission is marked failed, so sending
  it again registers it afresh (before, every retry got 409 "already waiting"). A
  job someone started on the laptop in that moment is left alone with its video.
- **Nothing starts from the phone.** Tracking a 90-minute match is hours of CPU (the
  Start button's estimates: about 7-12 h with the default detector, about 4-8 h with
  classic, on this laptop), one run at a time, and never auto-launched (CLAUDE.md),
  so a `ready` job waits on Overview's
  *Tracking from video* card ("Ready to track", "sent from the phone") until someone
  presses **Start tracking**: `POST /api/tracking/<file>/start`, **loopback only**
  (`laptop_only`; a paired phone gets 403), body `{"ball_detector": "default" |
  "classic"}` checked against the fixed `TRACK_DETECTORS` list (anything else 400).
  `TrackingJobs.launch_ready` appends the detector's arguments to the prepared ones
  (so a later Resume runs with the same settings) and launches. Start refuses a job
  already started ("This match has already been started - resume it instead if it
  stopped."), and refuses while another match is being tracked. Resume refuses a
  job never started ("use Start"); Dismiss removes a waiting job (the video stays,
  and the job's reserved staged name is released). Resume and Dismiss are
  loopback only too, as is the dashboard's track form (403 to a paired phone).
  **One Start is one run:** every state change of a job (start, prepare, Start,
  Resume, Dismiss) runs under one lock in the web app (`_one_change_at_a_time`,
  `webapp/tracking_jobs.py`), so two presses at once - two dashboard windows -
  launch one process and the other gets 409. Job records are read and replaced
  through `review.retry_while_busy`, so a record a status poll holds open for a
  moment is neither read as missing nor left saying "ready" with a run going.
- **The dashboard's track form does not overwrite a video waiting from the phone.**
  `POST /api/track` for the same video (same file name, date and opponent) whose
  job is `ready` answers 409 "This video is
  already waiting to be tracked on the laptop - press Start tracking on its card
  under Tracking on the Overview." (`_register_tracking`, `webapp/api.py`), so the
  phone's SHA-256-checked copy, its pros/cons/notes and `prepared_by` are kept.
  `POST /api/track` also claims the match's staging target (`_claim_target`)
  before saving anything, like a phone's `/complete`, so two registrations of one
  match never save over or delete each other's video; the second gets 409
  `"staging": "in_progress"` (also a different match against that opponent that
  day sent at the very same moment: it is only asked to try again a moment later).
  A different video against the same opponent that day is **not** refused (owner's
  decision, 2026-12-10, reversing the 2026-12-10 cross-review's refusal): it is
  registered as its own match under the next suffixed name, in its own folder.
- **Unchanged:** the pairing limits, per-phone submission ownership (a phone cannot
  reach another phone's submission on any route) and the integrity checks all apply
  to this path as before; the `start`, `resume` and dismiss routes and the track
  form are outside `/api/submissions` and laptop-only anyway.
- **Pros, cons and notes are carried, beside the tracker, not through it.** The
  tracking CLI has no options for them, so `_parse_track_fields` returns them as
  `journal` (blank fields dropped) and `TrackingJobs.prepare`/`start` keep them in
  the job record (`webapp/tracking_jobs.py`); they never reach the tracker's
  arguments. Once the tracker has staged the match, `_carry_journal`
  (`webapp/api.py`) writes them into the staged JSON's `pros`/`cons`/`notes`, under
  the file's `pending_lock` and saved atomically, and finalize puts them on the
  `match` row as for an imported match. It runs whenever the web app reports a
  staged job (`GET /api/tracking`, `GET /api/tracking/<file>`, a repeated
  `/complete`) and again before finalize, so nothing depends on the Overview having
  been open, and a `--restage` (which writes the file afresh) gets them back. Only a
  field the staged match leaves empty is filled, and a match already loaded is left
  alone (edit it in the Journal then). The dashboard's own track form carries them
  the same way. The phone's upload note says they are kept and added when tracking
  stages the match.

Tests: `tests/webapp/test_video_only.py` (35: 29 of 2026-12-09/10, the last 2 of
those covering the all-or-nothing registration; 3 of the 2026-12-10 cross-review,
whose journal test was reworked on 2026-12-11 into "an import that day takes the
next suffix"; and 3 new on 2026-12-11 - the journal guard for a match holding the
name anyway, a second phone video that day is a distinct match, and the phone
cannot resume or dismiss) and `tests/webapp/test_tracking.py` (distinct
matches from the form, reservation across a restart, laptop-only routes). The first 19 were each shown failing
on the code before the video-only change (17 failed, the 2 that passed check what
already held: the default detector passes no option, an export upload is
unaffected). The 8 journal tests came after: on the code before the carry, 6 failed
and 2 passed (the two that check nothing is written - a loaded match and a job with
no journal). Behaviour steps `phone-video-only` (Chromium and WebKit) and
`dashboard-ready-to-track` in `e2e/dashboard.json`; `dashboard-tracking-loaded`
checks a finalized tracked match's card reads "Loaded" with the match number and no
review button (Chromium, desktop and phone width, on the seeded server's finalized
tracked match).

## Tested in WebKit (2026-12-09)

`python scripts/e2e_check.py --engine webkit` runs the phone steps in Playwright's
WebKit with iPhone 13 (390x844) and iPhone SE (375x667, layout only) profiles, on
its own seeded server (port 5066, `e2e/output/webkit/`), so it never collides with a
Chromium run on 5055. The engine runs only the steps whose names start with
`phone-`, `companion-` or `webkit-` (the `engines` block in `e2e/dashboard.json`);
a step may also name the engines it is for. The harness serves the phone page on a
mapped host name through a small local forward proxy (`_MappingProxy`,
`e2e/harness.py`), so the page has a **non-secure origin** as on
`http://192.168.x.x`: no `crypto.subtle`, so the bundled hash-wasm hashing (normally
in a Web Worker started from `hashing.ts`, falling back to the page thread) is what
is exercised. WebKit-only steps check the file pickers (`accept` values, `multiple`,
no `capture`), the worker's hash across two worker instances, the no-worker
fallback, an upload backgrounded and taken offline mid-way, and layout at both sizes.

Found there and fixed: a file that fails to read (`NotReadableError`) is now read
again after 2, 4 and 6 s, then stops with a plain sentence (`readWithRetry`,
`frontend/src/mobile/uploader.ts`); the pairing page shows the laptop's own 401
sentence and handles 429 (keeps the scanned code, counts down, never retries by
itself). Found and **not** fixed: in WebKit on Windows the network process's memory
grew with the bytes uploaded (1,766 MB peak for a 1.6 GB upload); whether iOS
Safari does the same, and reloads the tab part-way through a multi-GB recording, is
unknown. What WebKit on Windows cannot show about an iPhone - memory limits, real
backgrounding, the Photos picker's transcoding, QR scanning, Wi-Fi - is why a real
iPhone check (`webkit.md`'s 13-step script in the 2026-12-09 report folder) is still
needed.

## Phone can't connect

If the phone shows "can't reach this page" or times out on the QR code's
address, the laptop is usually reachable in principle but something on
the way stops the phone. First, check the address: next to its pairing
code, `python webapp/app.py --lan` prints the address to open on the phone
(`http://<address>:5000/mobile#code=...`, the code already in the link),
Wi-Fi first, in the same order as the panel. Use that one, not an address
from Werkzeug's own "Running on" banner below it, which lists every
address the server answers on - on this laptop 127.0.0.1 and the VPN's
10.x address, neither of which the phone could reach. Then try, in order:

1. **Try the next address.** When the laptop has several, the panel lists
   them all. `webapp/companion.py` (`rank_addresses`) puts a 192.168.x.x
   address first when there is one, because on this laptop a VPN's 10.x
   address held the default route, ahead of the real Wi-Fi's 192.168.x
   address and WSL's vEthernet 172.x address. A network whose Wi-Fi really
   uses 10.x or 172.x keeps the default-route order, so the right one may
   be second.
2. **Make the network Private.** Windows Settings > Network & internet >
   Wi-Fi > this network > Network profile type: *Private*. On this laptop
   the home Wi-Fi was in the *Public* profile.
3. **Allow Python on Private networks.** Windows Security > Firewall &
   network protection > Allow an app through firewall: tick *Private* for
   `python.exe` (the one that runs `webapp/app.py --lan`). Windows does not
   allow it on Public networks by default, and allowing it there is not
   advised.
4. **Same Wi-Fi, no client isolation.** The phone must be on the same
   network as the laptop, not mobile data or a guest network. Guest,
   café, campus and some mesh networks turn on client (AP) isolation,
   which stops devices on the Wi-Fi from reaching each other; turn it off
   in the router, or use your home network.

What has and has not been checked: the VPN-first address order and the
Public profile were observed on the laptop. That the firewall is what
blocks the phone was **not** confirmed - no second device was available
to test with - so step 3 is the likely cause, not a measured one. There
is deliberately no unauthenticated "ping" page to test reachability from
the phone: widening what an unpaired device can reach is the owner's
security decision, not made here.

## Concurrency and privacy rules on the phone path (2026-12-09)

Read from the code in this worktree on 2026-12-09, not checked against a
running server or a real phone.

- **No laptop path in a phone reply.** Every `/api/submissions*` reply is
  built from `Submission.phone_view()` (`webapp/submissions.py`), which
  passes the stored upload manifest through `phone_safe_manifest()`: the
  manifest's own `path` is dropped and each file's `staged_as` is cut to its
  bare file or archive member name. Digests, sizes, timestamps and
  `all_verified` are kept. The stored manifest itself names folders under
  the user's home directory, and the LAN page is plain HTTP, so it must
  never be put into a phone reply directly. The on-disk record and the
  loopback-only laptop inbox keep the full manifest.
- **`"staging": "in_progress"` also covers another upload of the same
  match.** Besides a second `/complete` for the same submission, staging is
  refused while any other staging of the same date and opponent is running
  - another phone submission or the web form (`POST /api/import`).
  `_claim_target` (inside `create_api_blueprint`, `webapp/api.py`) keys the
  claim on `match_slug`, the prefix every `data/uploads/` and `data/media/`
  file of that match shares. Since 2026-12-10 the dashboard's track form
  (`POST /api/track`) claims it too. The claim only serialises the writes;
  which staged name each match gets is decided afterwards by
  `allocate_pending_name`, which skips names a tracking job has reserved. The reply is the same 409 with
  `"staging": "in_progress"` (`_staging_in_progress_response`); nothing is
  marked failed, so the phone's `completeWhenFree` simply asks again.
- **A file error names no path.** When staging fails with an operating
  system error, `_staging_failure_reason` stores and returns
  `STAGING_OS_ERROR` (`webapp/api.py`), a plain sentence, instead of the
  error's own text (which names a laptop path); the full error is logged.
- **Busy files on Windows.** The phone polls its submission record without
  the writer's lock, so a save can meet a read. `SubmissionStore` reads and
  replaces its files through `review.retry_while_busy`
  (`src/swingvision_import/review.py`), retrying a `PermissionError` for
  about 2.5 s before letting it through; tracking job records do the same
  (`webapp/tracking_jobs.py`). `pairing.json` is guarded by one
  lock per file, shared by every `PairingStore` over it (`_lock_for`,
  `webapp/pairing.py`), because the app-wide gate and the API each build
  their own store. A `pairing.json` still busy after its retries (20, about
  0.2 s) raises `PermissionError` (the request answers 500, which the
  phone's upload retries like a network wait - `isRetryable`, 5xx - rather
  than unpairing) instead of being read as empty: an empty read was
  written back over every pairing and owner, and its 401 made the phone
  throw its token away. A missing or damaged file still reads as no
  pairings.
- **Games still to check.** The staging reply carries `games_remaining`
  beside the flags (`_review_summary`, `webapp/api.py`); the phone shows
  that count, and leaves the line out (`null`, never 0) when a reply did
  not carry it.
- **`--lan` prints the phone address.** `lan_banner` (`webapp/app.py`)
  prints the pairing code and one link per LAN address with the code in
  it, Wi-Fi first - see "Phone can't connect" above.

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

## Wall practice from the phone (2026-12-17)

The phone form now opens with a **Match | Practice** slider
(`frontend/src/mobile/ModeToggle.tsx`: a two-radio `radiogroup`,
`aria-checked`, arrow keys move it, the thumb slides under the chosen one)
and one line under it saying what the mode means - Match: "Counts towards
your statistics and the rest of the app."; Practice: "Just for a look: its
numbers are shown for this session only and never count towards your
statistics." The choice is remembered on the phone.

Practice (`frontend/src/mobile/PracticeForm.tsx`) asks for the date (today by
default), an optional note and **one** video - no opponent, result, score,
export (it films only the player; one line says so), and a tick that only
the player is in the video or anyone else filmed agreed - checked by the
laptop as for a match (above). It is
sent through **the same** `/api/submissions` flow - same pairing token,
per-device ownership, 8 MB chunks with `X-Chunk-SHA256`, whole-file
SHA-256, resume after a reload/lock/Wi-Fi drop, same caps - with
`metadata.kind = "practice"`, validated by `webapp/practice.py
validate_practice_metadata` (date required and real, note at most 2000
characters; anything else ignored) before anything is written.

`/complete` for a practice submission (`PracticeRoutes.complete`,
`webapp/practice_api.py`) runs the same checks as for a match (every byte,
every SHA-256 declared and matching), then **moves** the verified video into
`data/media/practice/<date>_wall_<first 8 of the submission id>/` - no match
is staged, nothing goes to the pending folder or the database - writes
`upload-manifest.json` beside it, and marks the submission staged with an
empty `json_filename` and `staged_summary.practice_session`. A repeat
answers the same. If the move cannot be a rename (another disk), the file is
copied and hashed again against the phone's SHA-256 before the original goes.

On the laptop, the companion inbox labels it *Wall practice* (`practice`,
`practice_session` in `submission_view`), and the **Wall practice** panel on
the Overview lists it from `GET /api/practice` with Start / Resume / Render
skeleton overlay / Remove (`/api/practice/<id>/track|resume|render`,
`DELETE /api/practice/<id>`). **Every `/api/practice` route is
loopback-only** (`laptop_only`: 403 to a phone even with a paired token; 401
to an unpaired one, from the app-wide gate). No path was added to
`companion.is_public_path()`. Tracking and rendering are detached OS
processes (`practice.ScriptLauncher`, same flags and environment as
`tracking_jobs.SubprocessLauncher`), one heavy job at a time **across match
tracking and practice** (`PracticeJobs.busy` <-> `TrackingJobs.other_work`),
never relaunched by themselves. What the laptop shows and the checklist for
a first real session are in [practice-sessions.md](practice-sessions.md),
"From the phone".

**Limits on the path, checked for a one-hour video (5-12 GB):** Flask's
`MAX_CONTENT_LENGTH` (32 GiB) applies per request, i.e. per 8 MB chunk; the
per-chunk cap is 64 MiB; the per-submission cap on the declared total is
its own setting, `WebAppConfig.max_submission_bytes`, 256 GiB (until
2026-12-18 it was the same 32 GiB, which refused a 90-minute 4K60
recording - about 40 GB at an iPhone's 440 MB a minute - at its first
chunk, in a sentence counting bytes; the refusal now says GB); sizes are Python ints and JavaScript numbers (exact to
2^53). The phone reads the file with `file.slice(first, last + 1)` per chunk
in a Web Worker (`hashing.ts readAndHash`) - never the whole file - and keeps
the running SHA-256 state, saved after every chunk, so a reload resumes
hashing too. The laptop needs twice the file's size plus 1 GB free when the
first chunk arrives (the existing rule, which assumes staging copies; a
practice video is moved, so the real peak is once the size).

**Soak, 2026-12-17:** `python scripts/companion_soak.py --practice-http
--size-gb 6` - the real app (`create_app`) behind a real werkzeug HTTP
server on 127.0.0.1, a 6 GiB generated file sent as a practice submission
in 8 MB chunks, one request dropped mid-body, then the server stopped and
started again on a new port, the upload resumed from the server's own
`next_offset` (byte 2,575,302,656, 40% in - the dropped chunk was not
recorded). **Passed:** 6,442,450,944 bytes sent in 260.4 s including the
drop and the restart (**23.6 MB/s**, loopback, one request per chunk);
whole-file verification on the laptop 34.1 s; /complete 0.3 s (the file is
moved, not copied); the kept video re-hashed in 31.5 s. Source, laptop
(`server_sha256`) and kept file all SHA-256
`07be71c14c0aabc6aff6afafea246c7cf1212fecce798b38cce9d04fc8d485c7`; no match
staged; the session waits as *Ready to track*. Generating the file took
152.5 s. The generated file and every uploaded copy were deleted afterwards.

**What this does not prove:** a real iPhone's Safari (memory and speed with
a multi-GB file from Photos, the Web Worker's WebAssembly hashing speed),
what iOS does to the page when the screen locks, or a real Wi-Fi drop and
roaming. Loopback has no Wi-Fi in it: the MB/s above is the laptop's own
ceiling, not the phone's.
