"""Laptop-form upload names: a name with nothing ASCII in its stem keeps its extension.

werkzeug's secure_filename drops every non-ASCII character, so "練習.mov"
became "mov": saved with no extension, Film Review (which lists videos by
extension) did not show it, and an export saved as "..._xlsx" was not
recognisably an export. The phone already sends such a file as
"file-1.mov" (frontend/src/mobile/files.ts); this is the laptop form's side.
"""

from __future__ import annotations

import io

import pytest
from werkzeug.datastructures import FileStorage

from webapp.match_video import is_video
from webapp.uploads import save_uploaded_videos, save_uploaded_xlsx, upload_filename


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
