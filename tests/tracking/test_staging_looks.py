"""Tests for what staging says about the footage: crispness, in-chunk drift, gaps.

Crispness and drift read the video at staging, through
`TrackerStages.staging_reader`, so a re-stage of older checkpoints gets them
too and tracking is untouched.
"""

from __future__ import annotations

import re
from dataclasses import replace

import cv2
import numpy as np

from swingvision_import import review
from tracking import drift

from .conftest import render_court
from .test_pipeline import (  # noqa: F401 - fixtures
    SyntheticVideo,
    import_config,
    ingest,
    make_pipeline,
    scripted,
)


def _smeared_burst():
    """A bright block crossing the frame with three frames blended (a slow shutter)."""
    frames = []
    for k in range(14):
        image = np.full((120, 160), 40, dtype=np.float32)
        image[50:70, 5 + 4 * k : 25 + 4 * k] = 220
        frames.append(image)
    stack = np.stack(frames)
    return [
        np.repeat(np.rint(stack[k : k + 3].mean(axis=0)).astype(np.uint8)[:, :, None], 3, axis=2)
        for k in range(len(frames) - 2)
    ]


def test_staging_names_smeared_footage_and_a_court_that_moved_mid_chunk(
    calibration, camera, scripted, import_config, tmp_path  # noqa: F811
):
    court = render_court(camera, noise=0.0)
    moved = cv2.warpAffine(
        court, np.float32([[1, 0, 24], [0, 1, 18]]), court.shape[1::-1],
        borderMode=cv2.BORDER_REPLICATE,
    )  # fmt: skip
    reads = []

    def staging_reader(_video, start, end):
        reads.append((start, end))
        if end - start > 0.75:  # a crispness burst
            return _smeared_burst()
        if start < 304.0:  # chunk 0, and chunk 1's opening frames (300-303 s)
            return []
        return [moved if start >= 700.0 or 500.0 <= start < 600.0 else court]

    pipeline, fakes = make_pipeline(
        calibration, scripted, import_config, staging_reader=staging_reader
    )
    record = review.load_pending(ingest(pipeline, tmp_path))

    crisp = record.tracking["crispness"]
    assert len(crisp["values"]) == 16 and crisp["median"] < 0.8
    retraining = record.tracking["retraining"]
    assert retraining["measures"]["crispness"] == round(crisp["median"], 3)
    assert any(c.startswith("moving things smeared") for c in retraining["conditions"])

    looks = record.tracking["drift_probes"]
    # 1200 s in 300 s chunks, four looks a chunk. The camera moved inside
    # chunk 1 (whose opening frames could not be read, so no rise was asked
    # for) and again inside chunk 2; chunk 3 opened with the court already
    # where its looks find it, so they see no movement inside it - that is
    # the chunk-start check's job.
    assert looks["looks"] == 16 and looks["unjudged"] == 4 and looks["moved"] == 5
    assert looks["probes"][0]["reason"] == "no frame at 75.0s"
    assert looks["probes"][6]["start_alignment_px"] is None
    assert all(p["start_alignment_px"] is not None for p in looks["probes"][9:12])
    assert [p["status"] for p in looks["probes"][12:]] == ["steady"] * 4
    (note,) = [n for n in record.import_notes if n.startswith(drift.NOTE_START)]
    assert re.search(r"between 450s and 528s, by (29|30|31)px", note)
    assert re.search(r"between 675s and 753s, by (29|30|31)px", note)
    # The looks never count as tracking reads.
    assert not [r for r in fakes.video.reads if r[1] - r[0] <= 1.0]
    # 16 bursts; three frames for each look but chunk 0's, which stop at the
    # first; and the opening frames of chunks 1-3, asked for once each (chunk
    # 1's stop at the first).
    assert len(reads) == 16 + 12 * 3 + 4 + 1 + 2 * 3


def test_dropped_frames_are_named_even_when_no_point_was_found(
    calibration, scripted, import_config, tmp_path  # noqa: F811
):
    track, _ = scripted
    nothing = (replace(track, hits=(), bounces=(), nets=(), shots=()), [])
    gappy = SyntheticVideo(fps=10.0, vfr=True)
    gappy.times = gappy.times[(gappy.times < 100.0) | (gappy.times > 100.7)]
    pipeline, _ = make_pipeline(calibration, nothing, import_config, video=gappy)
    record = review.load_pending(ingest(pipeline, tmp_path))
    (note,) = [n for n in record.import_notes if n.startswith("The recording drops frames")]
    assert "1 gap(s) longer than 0.20s" in note and "No point was found" in note
    assert not any("drops frames now and then" in n for n in record.import_notes)
