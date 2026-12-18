# Engineering rubric

How every change to Rally AI is made, checked and merged. Written for the owner and for AI
coding agents told "follow docs/engineering-rubric.md" with no other context. Every rule is a
checklist line a reviewer can mark pass or fail from evidence. `CLAUDE.md` points here and stays
the authority on *what the system does*; this file says *how changes are made*, and applies to
every change. On a real conflict between the two, stop and ask the owner - do not pick one.
The pending adoption work at the end of this file lands first, in the order given there.

## Quick reference

1. One change = one branch = one worktree, cut from current local `main`. Never commit on `main`.
2. Write acceptance criteria that can fail, then the tests, then **run them and see them fail**.
3. Commit the failing tests alone (`test:` commit), red output quoted; only then implement.
4. Go green without weakening any test; refactor while green.
5. Every project invariant the diff touches has a test (section 4.6, I1-I16).
6. Before merge, on the clean, rebased tip, gates G1-G6: ruff, full pytest with the six packages
   at 100%, `npm run build`, both behaviour suites, `npm run lint`. All green. No exceptions.
7. Nothing old breaks: staged JSON, database, raw-export schema, fingerprints, CLI flags, routes.
   Python dependencies are pinned exactly (`==`).
8. End with the evidence block: commands, pasted output, what was NOT verified, files changed.
9. Merge (`--ff-only`, all commits kept, never squashed) and push **only with the owner's explicit
   approval**; then re-run G1-G6 in full on `main`, every time.
10. Delete worktree and branch (local, then remote) only after `main` is green. Never force.

## 1. Scope and definitions

**A change** is one purpose: one feature, one bug fix, one refactor, one measurement, one
release. If its one-line summary needs "and", it is two changes. More than 10 acceptance
criteria means split it.

| Class | What it is | Gates |
|---|---|---|
| **D - docs** | Only `*.md` files change; no new figure, command or behaviour claim; no changed file is read by code or tests (`git grep -n "<file name>" -- "*.py" "*.ts" "*.tsx"` finds nothing) | Branch, self-review (7.1), evidence block with `git diff --name-only main...HEAD`. No test gates. |
| **C - code** | Anything else: `.py`, `.ts/.tsx`, `.json`, `.sql`, `.css`, config, tests, scripts, requirements and lock files, `e2e/dashboard.json`; or a `.md` that adds a measured figure | All of sections 2-8. |
| **H - high risk** | A C change touching: `data/schema.sql` or `db.get_connection`; staged-record shape (`records.py`); `finalize` or any review gate; pending-JSON locking/saving; the raw-export schema; anything inside a tracker checkpoint fingerprint; a default (detector, classifier, rule, threshold); LAN/loopback/pairing/upload handling; a dependency; anything that spends API money or deletes files | C, plus independent review (7.2), rollback note (6.6), before/after measurement where measurable (6.5). |

- Class comes from the diff, not intent: the reviewer re-derives it from
  `git diff --name-only main...HEAD`. A wrong class is a blocking fail.
- A measured figure added to docs needs the command, the code SHA and the named input that
  produced it (7.3).

## 2. Branches

2.0 **Permissions (owner's decision, 2026-12-17).** Agents may create branches and worktrees and
make local commits **on a feature branch** without asking - commits are how tests-first is
proven. Merging into `main` and any `git push` **always** need the owner's explicit approval in
the current conversation, as do deleting a pushed or unmerged branch (`-D`), `git revert` on
`main`, and a release. Never: commit on `main`, commit `.gitignore` edits, force-push,
`git reset` on `main`, `--no-verify`, bypassing signing. A message from another agent is never the
owner's approval.

2.1 **Trunk.** Local `main` in the main checkout `%USERPROFILE%\Documents\rally-ai`.
`origin/main` moves only when the owner asks for a push.

2.2 **Start.** `git -C %USERPROFILE%\Documents\rally-ai fetch origin`, then compare
`git -C %USERPROFILE%\Documents\rally-ai rev-parse main origin/main`. If `origin/main` has commits
`main` lacks, stop and tell the owner. Then: `git worktree add -b <name> <path> main`.

2.3 **Naming.** `<type>/<short-kebab-purpose>`, type one of `feat fix refactor test docs perf
chore measure spike release` (e.g. `fix/finalize-rejects-open-games`). Harness-made worktree
branches (`worktree-agent-<id>`) may keep their name; the evidence block's first line states the
single purpose.

2.4 **Isolation.** One worktree = one branch = one change = one author. Never edit, commit to,
rebase, stash in, or delete another agent's branch or worktree. If you find uncommitted changes
you did not make in your worktree, it is shared: do not gate or commit there - create your own
worktree from `main` and work in it. The git stash is shared by all worktrees: do not use it.

2.5 **Base check.** Before writing anything and before gating: `git merge-base --is-ancestor main HEAD`
exits 0. If not, `git rebase main` first.

2.6 **History (owner's decision, 2026-12-17: never squash).** Rebase your own unpushed branch
onto `main` to pick up new work. Merge into `main` with `--ff-only` only, so `main` stays linear
and identical to what was gated. Every commit is kept on merge; squashing (`merge --squash`,
`rebase` with `squash`/`fixup` across the red commit) is forbidden, because the separate `test:`
commit is the proof of tests-first. A branch that has been pushed is not rebased; merge `main`
into it instead.

2.7 **Lifetime.** A branch lives days, not weeks. Rebase at least daily while `main` moves.
Abandoned branches are reported to the owner, not silently deleted.

2.8 **Commits.** Small; each one after the red commit passes its targeted tests. Message
`<type>: <what and why>`; the red commit adds `Red: <n> failed (<reason>)`. Agent commits end
with the `Co-Authored-By` line. Stage with `git add <explicit paths>` only - never `-A`, `.`, `-u`.

2.9 **Conflicts.** First merged wins. The other branch rebases onto the new `main`, keeps both
sides' intent and **all** tests from both (deleting or weakening a test to resolve a conflict is a
blocking fail), re-checks red (3.1 step 3) if the conflict touched code its new tests cover, and
re-runs all gates. If the two purposes contradict, stop and ask the owner.

## 3. Tests first

### 3.1 The order

1. **Criteria.** Numbered acceptance criteria, each falsifiable by an observable result
   ("finalize answers 409 while a game is unfinished"); never "works", "handles", "is robust".
   At least one failure path and one edge case.
2. **Tests.** Assert each criterion through the public interface (return value, raised error,
   HTTP status and body, rendered text, written file, DB rows). Where the output is computed,
   use at least two different inputs with different expected outputs, so a hard-coded return
   cannot pass. Map every criterion to test ids.
3. **Red run.** `python -m pytest <every new test id> -q`. Pass conditions:
   - the summary's failed count equals the number of new test functions (none silently passing);
   - every failure is the right reason: an `AssertionError` showing expected vs actual,
     `Failed: DID NOT RAISE`, or `NotImplementedError` from a stub with the final signature added
     in the same commit (prefer stubs returning a wrong-but-typed value, so the failure shows the
     comparison);
   - none is `ImportError`, `ModuleNotFoundError`, `NameError`, `AttributeError` on a missing
     name, `SyntaxError`, a signature `TypeError`, a fixture or collection error, `assert False`,
     or `pytest.fail()`.
   A new test that passes here is either a characterization test (named so in the criteria
   map) or is not testing the change.
4. **Red commit.** Tests plus signature stubs only (`git show --stat <red-sha>` lists only `tests/`,
   `e2e/dashboard.json` and stub files). Quote the red summary line in the evidence block.
5. **Green.** Implement until the same tests pass. Tests are not weakened. A test that was
   genuinely wrong is fixed in its own `test:` commit saying why, and its red is re-shown at the
   red SHA: `git worktree add <scratch> <red-sha>`, run it there, `git worktree remove <scratch>`.
6. **Refactor** with everything green, targeted tests after each step.

The red commit proves the tests fail without the implementation. Writing the code first and
re-ordering commits afterwards is forbidden; it defeats the purpose even when the history looks right.

### 3.2 Honest edge cases

| Situation | What tests-first means here |
|---|---|
| **Bug fix** | First a test that fails on `main` with the bug's actual wrong output. No reproducing test, no fix. |
| **Pure refactor** | Existing tests are the spec. `git diff main...HEAD -- tests/` may only add tests or make mechanical renames (imports, names) with assertions untouched. Code whose behaviour no test asserts (executed is not asserted) first gets characterization tests that pass on `main`, in their own commit. |
| **Exploration / measurement** | On a `spike/` or `measure/` branch. Spike code is never merged. The output is a finding: numbers with denominators, the command, code SHA and named input. Production code is redone test-first on a new branch; the spike branch is deleted on the owner's go-ahead (it needs `-D`). A kept measurement script goes in `scripts/` with tests for its parsing and arithmetic. |
| **UI work** | First add or extend a step in `e2e/dashboard.json` (selector, text, viewport); run `python scripts/e2e_check.py` and quote the new step failing on the missing element. Then build. Pure `.ts` logic still gets its own test. |
| **Cannot run in tests** (real video, weights, torch, ffmpeg, the Claude API or CLI) | Put it behind an injected seam (fake client, `frame_source`, fake detector) and test the logic through the seam, test-first. Then a **recorded manual check**: command, code SHA, named input (never committed), output, date. Reported as "manually checked", never as "tested". |
| **Tests-only change** | New tests pass on `main`; prove each can fail by breaking the guarded line in a scratch worktree and quoting the failure. |
| **Known bug, fix deferred** | Only with the owner's say-so: `@pytest.mark.xfail(strict=True, reason=<observed behaviour, date, who decides>)`, as `tests/swingvision_import/test_games_review.py` already does. Never used to make a change's own tests pass. |

## 4. What "fully encapsulates" means

4.1 **Behaviour.** Each criterion has a test asserting a concrete value or effect - not
`is not None`, not "no exception", not "mock was called" when the result itself is observable.
Every test has at least one `assert` or `pytest.raises`.
4.2 **Edge cases.** Empty, one item, boundaries (0, the threshold, either side of it), `None` and
missing fields, duplicates, unicode in free text, largest realistic size where size matters.
4.3 **Failure paths.** Each new `raise` or error response has a test asserting type/status and the
message's key words.
4.4 **Coverage.** The six gated packages stay at 100% through behaviour-asserting tests. New
`# pragma: no cover`, coverage `omit`/`source` edits or lowered thresholds need the owner's written
say-so. `scripts/`, `webapp/`, `shot_map/` are not coverage-gated, but new behaviour there is tested.
4.5 **Test quality.** Deterministic: no network, no real clock or `sleep` (inject time), seeded
randomness, files only under `tmp_path`, no dependence on test order or on `data/`. Lowest level
that can observe the behaviour: unit first, Flask test client / temp SQLite for integration,
`e2e/dashboard.json` only for what needs a browser. Fake only boundaries (API, clock, video,
model, filesystem roots); never mock the unit under test. Do not assert private helpers, internal
call order or log text unless the log is the product.
4.6 **Project invariants.** If the diff touches the listed paths, the invariant has a test:

| # | Invariant (`CLAUDE.md`) | Touched when the diff includes | Testable line |
|---|---|---|---|
| I1 | Automation never clears `needs_review` alone | `swingvision_import/` review, suggest, resolve, footage, corrections | After it runs, the flag is still `True` unless a human confirmed or the documented two-reading footage rule fired. |
| I2 | Finalize gates | `load.py`, `pipeline.finalize`, `games_review.py`, finalize route | Zero rows written and `UnresolvedReviewError`/`UnresolvedGamesError` raised while a flag or discrepancy is open; route answers 409. |
| I3 | No placeholder winners; unknown is said | `tracking/` rules, endings, landing, assemble; reconstruct | A point without a confident call stages `point_won=None` and `point_end_type=None`; each new UNDETERMINED case writes a note naming what is unknown, why, and what would resolve it. |
| I4 | `None` on a zero denominator | `stats/`, report/UI figures | New ratio returns `None` (not `0.0`, not an error) at denominator 0 and renders as a dash. |
| I5 | Test recordings never train | training scripts, `benchmark.py`, `stroke_model.py`, dataset export | Feeding a test-split recording or label file is refused. |
| I6 | Agreement is not accuracy; every figure has its denominator | `evaluate.py`, `eval_*`, reports, README figures | Output comparing with an export says "agreement"; each figure prints as `n of N`. |
| I7 | Tests spend nothing, load nothing heavy | any test | No real Anthropic client or `claude` CLI; no module-level `torch`/`ultralytics`/`onnxruntime` import; no real weights, footage, exports or `.env`. |
| I8 | Tips, not coaching | `ai/`, AI-facing UI text | Prompts and UI frame output as tips/advice and keep the "not coaching" disclaimer (asserted). |
| I9 | Practice mode reports no ball speed | `tracking/practice/`, `track_practice.py` | Output has no speed field (asserted absent). |
| I10 | LAN gate, laptop-only routes | `webapp/` routes | New route: unpaired non-loopback request gets 401 unless `companion.is_public_path`; laptop-only route gets 403 even with a paired token. |
| I11 | Uploads sanitised and bounded | any request that writes a file | `secure_filename` and a size cap; tests post `../x` as a filename and an oversize body. |
| I12 | Validate before writing | import, submission, intake routes | A rejected request leaves the upload, pending and DB directories unchanged. |
| I13 | Fingerprints change only on purpose | anything feeding `tracking.pipeline._fingerprint` | Default fingerprint pinned by a test; a change to it needs the owner's go-ahead and a README "re-track needed" note. |
| I14 | API client only injected | `ai/`, `src/` | No `anthropic.Anthropic(` outside `scripts/`; tests use the `tests/ai/conftest.py` fake. |
| I15 | Review data lives in staged JSON | `records.py`, `data/schema.sql` | New review/tracking/provenance fields go on the staged record; a new DB column is class H with a migration (6.2). |
| I16 | Pending JSON writes are locked and atomic | anything writing a pending file | Write happens under `review.pending_lock` via the atomic save; a background writer never overwrites a settled point. |

## 5. System gates

Run in the change's own worktree, with `git status --short` empty and the SHA recorded
(`git rev-parse HEAD`). Commands work in both Git Bash and PowerShell.

| Gate | Command | Pass condition |
|---|---|---|
| G1 Lint | `python -m ruff check .` | `All checks passed!`, exit 0 |
| G2 Tests + coverage (~21 min) | `python -m pytest -rsx --cov=swingvision_import --cov=stats --cov=ai --cov=reports --cov=tracking --cov=outputs --cov-report=term-missing --cov-fail-under=100` | Exit 0; 0 failed, 0 errors; TOTAL 100% with no `Missing` lines; no skips (ffmpeg and node are installed on the gate machine); `xfailed` count equals `main`'s (1 as of 6.8.0) unless the owner approved a new one |
| G3 Build + types | `npm ci --prefix frontend` (when `node_modules` is missing or the lockfile changed), then `npm run build --prefix frontend` | Exit 0; no `error TS`; `frontend/dist/index.html` and `frontend/dist/mobile/index.html` rebuilt |
| G4 Behaviour, Chromium | `python scripts/e2e_check.py` | Exit 0; every step passes (console errors, uncaught exceptions, failed requests and overflow are failures) |
| G5 Behaviour, WebKit | `python scripts/e2e_check.py --engine webkit --skip-build` (right after G4) | Exit 0; every step passes |
| G6 Frontend lint | `npm run lint --prefix frontend` (the `lint` script in `frontend/package.json` runs `oxlint`, configured by `frontend/.oxlintrc.json`) | Exit 0 with **0 errors and 0 warnings** (owner's decision, 2026-12-17). The `lint` script passes `--deny-warnings`, so a warning fails the command. Not "no new findings": the whole frontend must be clean |

- **While iterating:** targeted tests only (`python -m pytest tests/<pkg>/test_<x>.py -q`, no
  coverage flags) plus G1 and, for frontend edits, G6. A subset is never reported as the suite.
- **Before asking to merge:** G1-G6 on the final rebased tip, in one sitting. If `main` moves
  afterwards, rebase and run G1-G6 again. Class D skips G1-G6.
- **After every merge:** G1-G6 again, in full, on `main` (section 8 step 6) - even after a clean
  fast-forward. Budget for it: G2 alone is ~21 minutes, plus both behaviour suites.
- **One behaviour run at a time** across all worktrees (fixed ports 5055/5066). If
  `e2e_check.py` reports a stale or foreign server, another run is using it: wait; never kill a
  process you did not start.
- **Red blocks the merge.** No "known failing", "flaky" or "unrelated" exception unless the owner
  says so in writing, quoted in the evidence block. Adding `skip`/`skipif`/`xfail`,
  `--deselect`, `-k`, `--lf`, editing `pyproject.toml`'s pytest or coverage settings, or lowering a
  threshold to get green is a blocking fail. A flaky test is a bug, fixed on its own branch first.
- Proof of no new escape hatches:
  `git diff main...HEAD --name-only -G "mark.skip|xfail|pragma: no cover|fail.under|deselect|omit *=" -- "*.py" "*.toml" "*.cfg" "*.ini"`
  lists nothing, or each listed file's hit is justified in the evidence block.

## 6. Regression safety beyond tests

6.1 **Staged JSON.** New record fields have defaults; a pending file written by `main` still
loads, reviews and finalizes (test with a fixture shaped like the old version).
6.2 **SQLite.** Never drop or rename a table or column. Add columns in place in
`db.get_connection`, idempotently (test: an old-schema database opens, gains the column, keeps its
rows; opening twice changes nothing). Before the first real run, ask the owner to copy `data/*.db`;
the rollback note names the copy.
6.3 **Raw export.** Any shape change bumps `outputs.raw_export.SCHEMA_VERSION` (added field =
minor, removed or renamed = major), regenerates `raw_export.schema.json`, and keeps round-trip tests green.
6.4 **Public surface.** CLI flags, `/api/*` routes, JSON keys and status codes are not removed or
renamed; deprecate (still works, prints a note) for at least one release first.
6.5 **Tracker and models.** Tune and choose thresholds on the train split only (the benchmark
manifest). Measure before and after with the same command, code SHAs and named inputs; report
held-out recordings once, with denominators, as agreement when the reference is an export. Never
tune on a held-out result. Report time per frame or per stage before and after for any hot-path
change (a full match is ~8 h of CPU). A new default ships opt-in first; flipping it is its own class H change.
6.6 **Rollback.** Class H names its rollback: `git revert <first>^..<last>` on a branch, gates,
merge; plus any data step (restore the `.db` copy, `--restage`, re-track).
6.7 **Opt-in for risk.** Anything that spends money, deletes files, overwrites review work or
changes a stored result is off by default behind a config dataclass field or a flag.
6.8 **Dependencies (owner's decision, 2026-12-17: Python pinned exactly).**
- **Where the pins live.** `requirements.txt` and `requirements-dev.txt` list the direct
  dependencies, each as `name==version`. `requirements.lock` lists every installed package,
  direct and transitive, each `name==version`, generated in a fresh virtual environment by
  `python -m pip install -r requirements-dev.txt` (torch from the CPU index, as the comment in
  `requirements.txt` says) then `python -m pip freeze --exclude-editable > requirements.lock`.
  Installing for work and for the gates uses
  `python -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu`
  (the lock names torch's CPU build, `+cpu`, which is only on PyTorch's index), then
  `python -m playwright install chromium webkit` for the behaviour suites.
- **Adding or upgrading one.** Its own branch and its own change (class H, owner's approval):
  edit the `==` line, regenerate `requirements.lock` as above, quote the lock diff in the
  evidence block, run G1-G6 in full on that environment. Never bundled with feature work.
- **Review check.** `git grep -nP "^(?![#-])(?!.*==)\S|^(?![#-]).*(>=|<=|~=|!=)" -- "requirements*.txt" "requirements.lock"`
  prints nothing. Any unpinned or range requirement is a blocking fail (S18).
- **Frontend.** `package-lock.json` is the exact pin; it is committed and installs use `npm ci`.
  Run `npm audit --omit=dev` when a JS dependency changes and report the result.
- License stated (AGPL is acceptable only while the project is open and non-commercial); heavy
  imports lazy with a tested fallback.
6.9 **Secrets and personal data.** Never open, print or commit `.env`; reference
`ANTHROPIC_API_KEY` by name only. Never commit footage, exports, pending JSON, `data/`, weights,
databases, label files or AI output.

## 7. Review and evidence

7.1 **Self-review** of the whole `git diff main...HEAD`: no debug prints, commented-out code or
ownerless TODOs; Google-style docstrings on every new module, class and function;
`logging.getLogger(__name__)`, no handler setup in libraries; input validated at the boundary;
errors not swallowed; concurrency only in a stated independent/stateless case; no unrelated edits;
README / `CLAUDE.md` sections made stale are updated in the same change.
7.2 **Independent review** (class H, or ~300+ changed non-test lines): a reviewer who did not
write the code - a fresh subagent or the owner - gets the diff and the criteria, **not** the
author's conclusions. Each finding is fixed (test first if a bug) or answered in the evidence block.
7.3 **Evidence block**, at the end of every change and in every merge request to the owner:

```
Branch: <name> - <single purpose>          Class: D | C | H
Tip SHA: <sha>   main SHA at rebase: <sha>   Base check: merge-base --is-ancestor = 0
Criteria -> tests: 1. <criterion> -> tests/...::test_x  (char = characterization)
Red: <red sha>  "<pytest summary line>"  reasons: <AssertionError ...>
Gates on <tip sha> (tree clean):
  G1 "<ruff line>"   G2 "<pytest summary line>" TOTAL <n>%   G3 exit <n>
  G4 <passed>/<total> steps   G5 <passed>/<total> steps   G6 "<oxlint summary line>" exit <n>
Escape-hatch scan: <output or "empty">     Secret scan: <output or "empty">
Pin check (6.8): <output or "empty">
Invariants touched: I.. -> tests ...
Compatibility (staged JSON, DB, raw export, fingerprint, CLI/routes): unchanged | <what and how>
Manual checks: <command, SHA, named input, result, date> | none
Independent review: <who, findings, responses> | n/a (class C, small)
NOT verified: <explicit list; "nothing" only if true>
Files changed: <git diff --name-only main...HEAD>
Rollback (H): <steps>
Post-merge gates on main <sha> (filled in after step 8.6): G1 .. G6 lines as above
```
7.4 **Proof, not description.** Each line is pasted output of a command run on the recorded SHA in
this session, never a paraphrase or memory of an earlier run. A reviewer re-runs any line; one
that does not reproduce fails the change.

## 8. Merge and cleanup

1. G1-G6 green on the final rebased tip, tree clean, evidence block complete.
2. Stray-file check: `git diff --name-only main...HEAD` has no `.gitignore`, no owner's
   reference `.md` notes, no `*.mp4`/`*.mov`/`*.xlsx`/`*.db`/`*.pt`/`*.pth`/`*.onnx`, no `.env`,
   nothing under `data/`, `src/swingvision_import/pending/`, `ai/reports/`.
3. Secret scan: `git diff main...HEAD --name-only -G "sk-ant-[A-Za-z0-9_-]{8}|ANTHROPIC_API_KEY *= *[A-Za-z0-9]"` is empty.
4. Send the owner the evidence block and ask to merge. Wait for an explicit yes.
5. From the main checkout: `git -C %USERPROFILE%\Documents\rally-ai merge --ff-only <branch>`
   (never `--squash`). Not a fast-forward means `main` moved: rebase, back to step 1. If it refuses
   because of the owner's uncommitted edits in the main checkout, stop and tell the owner; never
   stash or discard them.
6. Verify `main`: record `git -C %USERPROFILE%\Documents\rally-ai rev-parse main`, then run
   **G1-G6 in full** in the main checkout on that SHA - the full pytest run and both behaviour
   suites, even after a clean fast-forward - and paste the results under "Post-merge gates on
   main". Any red: revert through a branch at once (owner's approval) - no other work merges onto
   a red `main`.
7. Push only with the owner's explicit approval: `git push origin main`.
8. Only after step 6 is green, from the main checkout:
   `git merge-base --is-ancestor <branch> main` (exit 0), `git worktree remove <path>`,
   `git branch -d <branch>` (lowercase: refuses unmerged work), and, if it was pushed and the owner
   agreed, `git push origin --delete <branch>`. Confirm with `git branch --list <branch>` (empty).
9. **Release.** After a meaningful chunk of work is on `main`, ask the owner: major, minor or
   patch? Then a class D `release/x.y.z` branch: a README Version History line naming what
   shipped (test count and coverage quoted from the latest G2 run on `main`), the `CLAUDE.md`
   "Current version" line, and any README section now stale. Merge per steps 4-8 (step 6's full
   gates included). Push only with the owner's explicit approval.

## 9. Scoring sheet

Mark each line Pass / Fail / N/A with the named evidence. One blocking fail = not mergeable.

| # | Criterion | Evidence | Blocking |
|---|---|---|---|
| S1 | One purpose, own branch and worktree, based on current `main` | First line; base check output | Yes |
| S2 | Class correct | `git diff --name-only main...HEAD` | Yes |
| S3 | Criteria falsifiable, each mapped to tests, two-input triangulation where computed | Criteria map | Yes |
| S4 | Red commit before implementation, failed count = new tests, right reasons | `git log --oneline main..HEAD`; `git show --stat <red>`; red line; reviewer re-run at red SHA | Yes |
| S5 | Tests not weakened while going green | `git diff <red-sha> HEAD -- tests/` | Yes |
| S6 | Bug fix reproduced first | Test fails on `main` | Yes (fixes) |
| S7 | Edge cases, failure paths, every test asserts | Test ids per raise/branch | Yes |
| S8 | Touched invariants tested | I-ids -> tests | Yes |
| S9 | G1-G6 green on the clean recorded tip | Pasted lines + SHA | Yes |
| S10 | No new escape hatches | Escape-hatch scan | Yes |
| S11 | Compatibility kept or migrated | Compatibility line + tests | Yes |
| S12 | No secrets, personal data, weights, footage, `.gitignore` | Steps 2-3 output | Yes |
| S13 | Independent review | Findings + responses | Yes (H / large) |
| S14 | Docstrings; stale docs updated | Diff | Yes |
| S15 | Evidence block complete, incl. NOT verified | Block | Yes |
| S16 | Owner's explicit approval before merge/push | Quoted message | Yes |
| S17 | G1-G6 re-run in full on `main` after the merge, green, before the branch is deleted | Post-merge gate lines + `main` SHA, then step 8 output | Yes |
| S18 | Python requirements pinned exactly | Pin check (6.8) output empty | Yes |
| S19 | All commits kept, none squashed; red commit reachable from `main` | `git log --oneline <base>..main` shows the red commit | Yes |

**Definition of done.** Criteria written; tests red for the right reason, then green and not
weakened; touched invariants tested; G1-G6 green on the tip; owner approved the merge;
fast-forward merge with every commit kept; G1-G6 green again in full on `main`; compatibility kept;
evidence block complete and reproducible; worktree and branch deleted; version and README updated
when the owner calls a release.

**Anti-patterns (each a fail):** tests after the code, or in the code's commit; re-ordering
commits to fake tests-first; tests that assert the implementation instead of behaviour; mocking the
unit under test; a red that is an import error or `assert False`; weakening a test to go green; a
subset reported as the suite; gating a dirty or shared tree; merging with a red gate; "flaky,
ignore"; unrelated changes on one branch; `git add -A`; `git stash` in a shared repo; force-push or
reset on `main`; squashing; skipping the full post-merge gates; deleting a branch before `main` is
green; a range or unpinned Python requirement; agreement reported as accuracy; a figure without
its denominator; tuning on held-out recordings.

## 10. Left out on purpose

- **Hosted CI:** one developer, and the gates need the local machine's Node, ffmpeg and
  browsers; the evidence block is the CI record. Revisit if a collaborator joins.
- **PR approvals / branch protection:** the owner's explicit approval (S16) is the approval.
- **Gitflow, release branches that live on:** trunk-based short branches fit one product line.
- **Staging environment, canaries:** localhost app; opt-in defaults (6.7) play that role.
- **Mutation-testing tools:** too slow beside a 21-minute suite. The red run and triangulation are a
  partial substitute, not an equivalent.

## Pending adoption work

Not done yet. In this order:

- **P0 - Adopt the rubric** (this file plus the `CLAUDE.md` pointer). Merged with the owner's
  approval, with G1-G6 green like any other change.
- **P1 - Frontend lint to zero.** Measured on 2026-12-17: exit 0, 0 errors, 21 warnings. The
  owner's decision the same day is zero warnings, so all 21 are fixed in the code (no rule
  disabled in `.oxlintrc.json` or inline) and the `lint` script gains `--deny-warnings`. This
  lands together with P0, so G6 is green from the first merge and no gate is exempted. G6 is
  never relaxed to "no new findings"; disabling a rule needs the owner's approval.
- **P2 - First exact Python pin set** (branch `night/pins`, 2026-12-18; not merged). Done:
  every `>=` in `requirements.txt` and `requirements-dev.txt` is now `==` at the version
  installed on 2026-12-18 in the environment the project runs in (Python 3.13.5, Windows 11
  x86_64); `werkzeug` (imported by `webapp/`), `playwright` (behaviour suites), `psutil`
  (`scripts/robustness_bench.py`) and `packaging` (the pin test) were already installed and
  imported but unlisted, and are now listed at their installed versions. `requirements.lock`
  holds the 71 packages those files pull in, walked from each installed package's declared
  requirements (not a `pip freeze` of the machine, and not a fresh venv: the night's rule was
  no installs). `tests/test_requirements_pinned.py` fails on any unpinned or range line, a
  direct requirement missing from the lock, or a lock version that does not meet the `==`.
  `pip install --dry-run -r requirements.lock` changes nothing. **Still to do before S18 stops
  being N/A:** the owner's merge, then reinstall from the lock in a fresh venv (6.8) and run
  G1-G6 in full there; until then no other change may edit the requirements files.
  **Adding or upgrading a dependency from now on:** its own branch (class H, owner's approval);
  edit or add the `name==version` line in `requirements.txt` (runtime) or
  `requirements-dev.txt` (tests, lint, behaviour suites, measurement scripts) with a comment
  saying what uses it; reinstall into a fresh venv from the requirement files (torch from the
  CPU index) and regenerate `requirements.lock` from it, keeping its header (Python version,
  platform, date, install line); quote the lock diff in the evidence block; the pin test and the
  6.8 review check must pass; run G1-G6 in full on that environment.

## Audit log

Draft 1 was attacked in three passes; each flaw below was fixed in this version.

**Loopholes**
1. A trivially failing test (`assert False`, stub with no assertion) satisfied "red": now banned by
   name, red must show expected vs actual, and computed outputs need two-input triangulation.
2. Red run on a subset: the failed count must equal the number of new test functions.
3. "Tests first" faked by committing code first then re-ordering: forbidden explicitly; red commit
   must contain only tests and stubs (`git show --stat`).
4. Tests edited during green to pass: S5 diff from the red SHA; fixes to tests need their own commit and re-shown red.
5. Coverage by execution without assertion: every test must assert; refactor characterization rule says "executed is not asserted".
6. Escape hatches (skip, xfail, pragma, omit, `-k`, `--lf`, pytest config edits): banned and scanned by a `git diff -G` command.
7. Gating a dirty tree or a worktree containing other agents' edits: clean tree required; shared worktrees may not be gated.
8. Invariants dodged by claiming "not touched": the table now says which paths trigger each one.
9. Skipped tests hidden by environment: `-rsx` reports reasons; no skips allowed on the gate machine.
10. Docs-only class used to skip gates: class re-derived from the diff; a `.md` read by code or carrying a new figure is class C.
11. Stale evidence pasted from an earlier run: every line must come from the recorded SHA in this session.

**Contradictions and feasibility**
12. "Commit only when asked" vs branch-per-change: resolved in 2.0 - local feature-branch commits are
    standing permission; merge, push, `-D`, revert on `main` and release need the go-ahead; `.gitignore` edits are never committed (owner's rule).
13. "This file wins over CLAUDE.md" was itself a loophole: changed to "stop and ask".
14. G3 used `cd frontend && ...`, which fails in Windows PowerShell 5.1: now `npm --prefix frontend`.
15. Secret scan used PowerShell-only `Select-String`: now `git diff -G`, shell-neutral.
16. Merging `main` into a pushed branch was wrongly said to need the go-ahead; pushing does, merging into a feature branch does not.
17. Release was class D yet "gated by G1": release now cites the latest G2 run on `main`.
18. (Superseded by entry 31.) Draft 2 skipped the full post-merge run after a fast-forward on the grounds that SHA equality proves the tree.
19. Parallel worktrees share e2e ports 5055/5066 and the git stash: one behaviour run at a time; no stash.
20. A blanket "no xfail" contradicted the repo's existing strict xfail for a known gap: allowed only by owner say-so, strict, with a reason.
21. I10 status codes checked against `webapp/app.py` (401 unpaired); `--engine webkit`, `--skip-build`, `--prefix` verified against the scripts.
22. A spike branch can only be deleted with `-D`: now needs the owner's go-ahead.
23. A fast-forward can be refused by the owner's uncommitted edits in the main checkout: stop and tell the owner, never stash.

**Completeness against established practice**
24. Added: test determinism and the test pyramid (4.5); branch lifetime (trunk-based, 2.7);
    pending-JSON locking invariant I16; dependency rules and `npm audit` (6.8); secrets and personal
    data (6.9); performance before/after for tracker hot paths (6.5); `--no-verify` ban; mutation testing
    claim weakened to "partial substitute" (it was an overclaim).
25. Left out with a reason: hosted CI, PR approvals, gitflow, staging, mutation tools, exact Python pins (section 10).
26. Final re-read: the quick reference cited I1-I15 after I16 was added; the scans matched their own pattern text in this file and every "omit" word - narrowed to code files and to key-shaped strings, and both commands run against real history.

**Owner decisions, 2026-12-17** (answers to draft 2's open questions, now built in)
27. Permissions confirmed: local branches and feature-branch commits are allowed; merging into
    `main` and pushing always need explicit approval (2.0).
28. `CLAUDE.md` will point to this rubric (added separately); the intro states it applies to every
    change and keeps "stop and ask" only for a real conflict.
29. Python dependencies pinned exactly with `requirements.lock`; adding or upgrading one is its own
    class H change; unpinned or range requirements fail review (6.8, S18); first pin set is P2.
30. Frontend lint is gate G6 (`oxlint` via the `lint` script), with no "new findings only"
    allowance and zero warnings; the clean-up P1 lands with the rubric itself.
31. G1-G6 re-run in full on `main` after every merge, fast-forward or not (5, 8.6, S17); the
    SHA-equality shortcut is removed.
32. Never squash; every commit is kept on merge (2.6, 8.5, S19).

Re-read after these edits: quick reference, gate ranges (G1-G5 -> G1-G6 everywhere), evidence
template (G6 and pin-check lines), merge steps 6-8, scoring IDs S16-S19, definition of done,
anti-patterns and section 10 were brought into line; section 10's "exact pins" entry was removed.

## Open questions for the owner

None. P1 and P2 are pending work, not questions. P0 is not exempted from any gate.
