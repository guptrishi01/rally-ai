"""Requests in flight are kept per match (frontend/src/inFlight.ts).

Critic round 3 (R3-S6): the Journal kept one "coaching" flag, so match A's
reflection arriving cleared the spinner while match B's paid request was
still out, and a second paid call could be sent for B.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _run(expression: str):
    script = (
        f"import({json.dumps((_SRC / 'inFlight.ts').as_uri())})"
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


def test_one_match_finishing_leaves_the_other_in_flight():
    result = _run(
        "(() => { const a = m.begin(new Set(), 1); const ab = m.begin(a, 2);"
        " const b = m.finish(ab, 1);"
        " return [[...a], [...ab], [...b], m.begin(b, 2), [...m.begin(b, 1)]] })()"
    )
    # A's answer arrives: B is still in flight, so B cannot be sent again; A can.
    assert result == [[1], [1, 2], [2], None, [2, 1]]


def test_the_journal_guards_its_paid_call_with_it():
    page = (_SRC / "tabs" / "Journal.tsx").read_text(encoding="utf-8")
    assert "begin(coachingFor.current, forMatch)" in page
    assert "finish(coachingFor.current, forMatch)" in page
    assert "setCoaching(false)" not in page
