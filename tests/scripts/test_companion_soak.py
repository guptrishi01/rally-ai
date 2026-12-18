"""The companion soak exercises what it says it exercises.

Critic round 3: the in-process run's "connection cut off mid body" fired
at 2% per chunk, so most small runs never tried it and still passed
(R3-K1); the --http run's interruption positions collided for few chunks,
skipping interruptions or indexing past the end (R3-K2).
"""

from __future__ import annotations

import pytest

from scripts import companion_soak as soak

_KB = 1024


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_in_process_run_cuts_a_request_off_mid_body(tmp_path, seed):
    stats = soak.soak(256 * _KB, 8 * _KB, seed, tmp_path, stage=False)
    assert stats["chunks"] == 32
    assert stats["cut_off_requests"] >= 1
    assert stats["corrupted_rejected"] == 1 and stats["duplicates"] >= 1


@pytest.mark.parametrize("chunks", range(soak.MIN_HTTP_CHUNKS, 60))
def test_the_http_interruptions_never_share_a_chunk(chunks):
    at = soak.interruption_plan(chunks)
    assert set(at) == {"cut_off", "restart", "duplicate", "out_of_order", "quiet"}
    # Out of order sends the next chunk first, so it uses two.
    used = [*at.values(), at["out_of_order"] + 1]
    assert len(set(used)) == len(used), at
    assert min(used) >= 1 and max(used) <= chunks - 1, at


@pytest.mark.parametrize("chunks", range(0, 7))
def test_too_few_chunks_is_refused_not_passed(chunks):
    assert soak.MIN_HTTP_CHUNKS == 7
    with pytest.raises(soak.SoakFailure, match=f"{chunks} chunk"):
        soak.interruption_plan(chunks)
