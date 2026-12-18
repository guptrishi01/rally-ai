"""The practice footage review's polling decisions (frontend/src/practice/reviewPoll.ts).

Critic round 3: a failed poll replaced the whole page and remounted the
video (R3-X1), every poll dropped the fetched overlay windows (R3-X2), and
a failed window was asked for again on every frame (R3-X3). The decisions
are pure functions; Node runs them here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_TS = Path(__file__).resolve().parents[2] / "frontend" / "src" / "practice" / "reviewPoll.ts"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _run(expression: str):
    """Evaluates a JS expression with the module bound to `m`."""
    script = (
        f"import({json.dumps(_TS.as_uri())})"
        f".then((m) => console.log(JSON.stringify({expression})))"
    )
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if done.returncode != 0 and "Unknown file extension" in done.stderr:
        pytest.skip("this Node cannot load TypeScript directly")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _doc(**changes) -> dict:
    doc = {
        "skeleton": {"available": False},
        "skeleton_job": {"state": "running", "progress": {"percent": 10}},
        "frame_size": [640, 360],
        "range": [0, 60],
        "tracks": True,
        "hits": {"t": [1.0, 2.0]},
        "wall": {"calibrated": False},
    }
    doc.update(changes)
    return doc


def _step(previous, nxt, forced=False) -> str:
    return _run(f"m.pollStep({json.dumps(previous)}, {json.dumps(nxt)}, {json.dumps(forced)})")


def test_a_first_document_is_taken_whole():
    assert _step(None, _doc()) == "replace-and-clear"


def test_a_poll_that_only_moved_progress_keeps_the_document_and_its_windows():
    moved = _doc(skeleton_job={"state": "running", "progress": {"percent": 40}})
    assert _step(_doc(), moved) == "job"


def test_a_poll_with_nothing_new_changes_nothing():
    assert _step(_doc(), _doc()) == "same"


def test_a_finished_skeleton_replaces_the_document_and_drops_the_windows():
    done = _doc(skeleton={"available": True, "keyframes": 90}, skeleton_job={"state": "done"})
    assert _step(_doc(), done) == "replace-and-clear"


def test_the_reviewers_own_change_replaces_the_document_but_keeps_the_windows():
    marked = _doc(wall={"calibrated": True})
    assert _step(_doc(), marked, forced=True) == "replace"
    # Without the caller saying so, a poll does not look at the wall.
    assert _step(_doc(), marked) == "same"


def test_a_retracked_session_drops_the_windows():
    assert _step(_doc(), _doc(hits={"t": [1.0, 2.0, 3.0]})) == "replace-and-clear"


def test_a_failed_load_takes_the_page_only_when_nothing_is_loaded():
    assert _run("[m.loadFailureView(false), m.loadFailureView(true)]") == ["page", "inline"]


def test_a_failed_window_waits_longer_each_time_up_to_a_ceiling():
    delays = _run("[1, 2, 3, 4, 20].map(m.retryDelayMs)")
    assert delays == [2000, 4000, 8000, 16000, 60000]


def test_a_failed_window_is_not_asked_for_again_until_its_wait_is_over():
    first, second, answers = _run(
        "(() => { const a = m.failedAgain(undefined, 1000); const b = m.failedAgain(a, 5000);"
        " return [a, b, [m.mayFetch(undefined, 0), m.mayFetch(a, 1016), m.mayFetch(a, 2999),"
        " m.mayFetch(a, 3000), m.mayFetch(b, 8999), m.mayFetch(b, 9000)]] })()"
    )
    assert first == {"failures": 1, "retryAt": 3000}
    assert second == {"failures": 2, "retryAt": 9000}
    assert answers == [True, False, False, True, False, True]


def test_an_answer_from_before_the_windows_were_cleared_is_dropped():
    assert _run("[m.isCurrent(3, 3), m.isCurrent(2, 3)]") == [True, False]


def test_the_page_uses_these_decisions():
    page = (_TS.parent / "PracticeReview.tsx").read_text(encoding="utf-8")
    for name in ("pollStep", "loadFailureView", "failedAgain", "mayFetch", "isCurrent"):
        assert f"{name}(" in page, name
    assert "overlay data could not be loaded" in page
    assert "Try again" in page
