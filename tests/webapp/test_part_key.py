"""The upload pairing key: one rule, the same on the server and in the browser.

The browser previews the pairing before anything is uploaded
(frontend/src/partKey.ts); the server makes it (webapp/uploads.part_key).
Both are checked against the same cases, so a preview can't promise a
pairing the server then doesn't make (2026-11-27 audit, W13).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from webapp.uploads import part_key

_CASES = json.loads((Path(__file__).parent / "part_key_cases.json").read_text(encoding="utf-8"))
_TS = Path(__file__).resolve().parents[2] / "frontend" / "src" / "partKey.ts"


@pytest.mark.parametrize("filename, key", _CASES)
def test_the_server_pairs_on_the_shared_rule(filename, key):
    assert part_key(filename) == key


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the browser's rule")
def test_the_browser_preview_pairs_on_the_same_rule():
    script = (
        f"import({json.dumps(_TS.as_uri())}).then((m) => "
        f"console.log(JSON.stringify({json.dumps([c[0] for c in _CASES])}.map(m.partKey))))"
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
    assert json.loads(done.stdout) == [c[1] for c in _CASES]
