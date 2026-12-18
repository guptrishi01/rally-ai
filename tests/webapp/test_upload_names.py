"""Laptop-form upload names: a name with nothing ASCII in its stem keeps its extension.

werkzeug's secure_filename drops every non-ASCII character, so "練習.mov"
became "mov": saved with no extension, Film Review (which lists videos by
extension) did not show it, and an export saved as "..._xlsx" was not
recognisably an export. The phone already sends such a file as
"file-1.mov" (frontend/src/mobile/files.ts); this is the laptop form's side.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from werkzeug.datastructures import FileStorage

from webapp.match_video import is_video
from webapp.uploads import part_key, save_uploaded_videos, save_uploaded_xlsx, upload_filename


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("練習.mov", "video.mov"),
        ("テニス.MOV", "video.MOV"),
        ("IMG 1234.MOV", "IMG_1234.MOV"),
        ("Übung am Montag.mp4", "Ubung_am_Montag.mp4"),
        ("set2.xlsx", "set2.xlsx"),
        ("", ""),
        ("練習", ""),
    ],
)
def test_upload_filename_keeps_the_extension(given, expected):
    assert upload_filename(given, fallback="video") == expected


def test_a_unicode_named_video_is_saved_as_a_video(tmp_path):
    saved = save_uploaded_videos(
        [FileStorage(io.BytesIO(b"v"), filename="練習試合.mov")],
        date="2026-12-18",
        opponent="Alex",
        media_dir=tmp_path,
    )
    assert len(saved) == 1
    assert is_video(saved[0])


def test_a_unicode_named_export_is_saved_as_an_xlsx(tmp_path):
    saved = save_uploaded_xlsx(
        FileStorage(io.BytesIO(b"x"), filename="試合.xlsx"),
        date="2026-12-18",
        opponent="Alex",
        uploads_dir=tmp_path,
    )
    assert saved.suffix == ".xlsx"


# --- Multi-part uploads named wholly in another script ------------------------
# The pairing key keeps letters of every script (tests/webapp/part_key_cases.json),
# so "セット一.xlsx" pairs with "セット一.MOV" and not with "セット二.MOV".


def _upload_parts(client, xlsx_bytes, exports, videos):
    data = {
        "xlsx_files": [(io.BytesIO(xlsx_bytes), name) for name in exports],
        "video_files": [(io.BytesIO(b"clip bytes"), name) for name in videos],
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }
    return client.post("/api/import", data=data, content_type="multipart/form-data")


def test_the_laptop_form_pairs_parts_named_in_japanese(
    client, xlsx_bytes, webapp_config, import_config
):
    from swingvision_import.review import load_pending

    response = _upload_parts(
        client,
        xlsx_bytes,
        exports=["セット二.xlsx", "セット一.xlsx"],
        videos=["セット二.MOV", "セット一.MOV"],
    )

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert [(p["export"], p["videos"]) for p in body["parts"]] == [
        ("セット一.xlsx", ["セット一.MOV"]),
        ("セット二.xlsx", ["セット二.MOV"]),
    ]
    saved = sorted(p.name for p in (webapp_config.media_dir / "2026-08-06_Alex").iterdir())
    assert saved == ["part01__video.MOV", "part02__video.MOV"]
    # Both exports are kept: both sanitize to "export.xlsx", and the second
    # must not overwrite the first.
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    assert len(set(record.source_files)) == 2


_FILES_TS = Path(__file__).resolve().parents[2] / "frontend" / "src" / "mobile" / "files.ts"


def _slot_names(names: list[str]) -> list[str]:
    script = (
        f"import({json.dumps(_FILES_TS.as_uri())}).then((m) => console.log(JSON.stringify("
        f"m.slotNames({json.dumps(names)}.map((n) => ({{ name: n }}))))))"
    )
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the phone's rule")
def test_the_phone_names_unicode_parts_so_the_laptop_pairs_them_in_order():
    slots = _slot_names(["セット二.xlsx", "セット一.xlsx", "セット一.MOV", "セット二.MOV"])
    # Same part, same slot stem; numbered in the order the laptop sorts the
    # names in (its natural sort), so play order survives the renaming.
    assert slots == ["file-2.xlsx", "file-1.xlsx", "file-1.mov", "file-2.mov"]
    keys = [part_key(s) for s in slots]
    assert keys[1] == keys[2] and keys[0] == keys[3] and keys[0] != keys[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the phone's rule")
def test_the_phone_keeps_one_unicode_video_as_file_1_and_ascii_names_as_they_are():
    assert _slot_names(["練習.mov"]) == ["file-1.mov"]
    assert _slot_names(["set2.xlsx", "セット.MOV"]) == ["set2.xlsx", "file-1.mov"]
    # Names with no letters at all to pair on stay apart, one number each.
    assert _slot_names(["🎾.mov", "🏆.mov"]) == ["file-1.mov", "file-2.mov"]
