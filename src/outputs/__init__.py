"""Rally AI's output surfaces: the versioned raw data export and rendered video.

Two features, kept apart from the pipelines that produce the data:

* `raw_export` - one match (staged JSON and/or finalized SQL) written as a
  versioned JSON document and as CSV tables, with units, the coordinate
  frame, the clock, provenance per value and review status per point.
* `timeline` / `overlay` / `highlights` / `media` - overlay clips and
  highlight reels cut from the original recording, drawn only from the app's
  own tracking (never from a SwingVision export), synchronised to the video's
  presentation timestamps.

Nothing here writes to SQL or to the staged JSON: both features only read.
"""
