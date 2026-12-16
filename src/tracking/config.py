"""Configuration for the independent tracker.

One frozen `TrackerConfig` holds a nested, frozen config per pipeline stage
(`video`, `court`, `calibration`, `models`, `players`, `ball`, `events`,
`strokes`, `segment`, `assemble`, `pipeline`, `retraining`). Later
phases add their own stage config as a new field with a default, so nothing
already built has to change when they do.

Every pixel threshold is expressed as a **fraction of the image** (its width
or its diagonal), never as a raw pixel count, so the same config works on a
1920x1080 recording and on a 640x360 test fixture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class VideoConfig:
    """Settings for decoding a recording and indexing its timestamps.

    Attributes:
        reject_vfr: When True, `video.load_video` refuses a recording whose
            frame timestamps are irregular (`VariableFrameRateError`).
            Off by default: the frame iterator always carries each frame's
            real presentation timestamp, so irregular timing is handled, not
            assumed away - and the one real recording this was built
            against has 610 dropped-frame gaps in 342,928 frames.
        vfr_jitter: How far a frame-to-frame gap may sit from the median
            gap, as a fraction of it, before that gap counts as irregular.
            0.15 absorbs time-base rounding (a 1/600 time base shows 60fps
            as gaps of 9, 10 and 11 ticks) without hiding a dropped frame.
        checksum_chunk_bytes: Read size used when hashing the file.
        decode_timeout_seconds: How long to wait for ffmpeg to exit after
            its output has been consumed, before it is killed.
        truncation_seconds: A file whose frames stop this much short of
            the duration its header declares is reported as cut short.
    """

    reject_vfr: bool = False
    vfr_jitter: float = 0.15
    checksum_chunk_bytes: int = 4 * 1024 * 1024
    decode_timeout_seconds: float = 30.0
    truncation_seconds: float = 2.0


@dataclass(frozen=True)
class CameraBounds:
    """Where a camera recording *this* court can be: behind its near baseline.

    The tracker is built for a fixed camera behind one baseline, looking
    down the court (`court.detect_court` says so when it abstains). Every
    homography fixes a camera position (`court.camera_geometry`), so a court
    placement can be checked against that: the lines of a neighbouring
    court, seen through a fence, fit only with the camera far to that
    court's side or far behind it - which is not where a camera recording
    a match on it would be. These are physical limits, not tuned values:
    on the four recordings measured (2026-08-21, 2026-08-18 parts 1 and 2,
    2026-12-01) the camera sat 6.2-6.3 m behind the baseline, 0.0-0.8 m
    from the centre line and 2.2-2.8 m up, yawed 0-3 degrees; the wrong
    fits on 2026-08-18 part 2 put it 18 m and 31 m to the side, 57 m back,
    or nowhere a real camera could be.

    Attributes:
        enabled: Check court placements against these limits. Off restores
            the search's behaviour before the check existed.
        min_setback_m: Closest the camera may be to the near baseline,
            metres behind it (negative: standing on the court).
        max_setback_m: Furthest behind the near baseline it may be. A
            court's back run-off is about 6.4 m; this allows a stand far
            behind the fence, not a court beyond another one.
        max_lateral_m: Furthest from the centre line, sideways, it may be.
            Half the doubles width (5.49 m) plus 1.5 m: a camera further
            out is beside the court, not behind it - and a court whose
            lines fit only from there is another court.
        min_height_m: Lowest the lens may be above the court surface.
        max_height_m: Highest it may be.
        max_yaw_deg: Largest angle, either way, between the camera's view
            and the court's long axis: it must look down the court.
        min_baseline_share: Smallest share of the frame's width the near
            singles baseline (8.23 m) may span, unclipped. The court being
            played on is the picture's subject: from 6.3 m behind it with a
            73-degree lens (all four recordings) it spans 0.86-0.9 of the
            width; 0.4 still allows a main lens about 14 m back or an
            ultra-wide about 7 m back. Measured wrong fits on 2026-08-18
            part 2 spanned 0.07-0.26. Unlike the camera position, this is
            read straight off the picture, so it holds even for a skewed
            fit whose recovered camera is unreliable.
        max_centre_offset: Furthest either baseline's centre mark may lie
            from the frame's vertical midline, as a fraction of its width
            (the near one may be below the frame, as from a high camera;
            the far one must be inside it top to bottom). Players play
            either side of the centre line and both must be in view, so a
            camera recording this court has it near the middle: 0.00-0.09
            on all four recordings. Wrong fits on 2026-08-18 part 2 put a
            centre mark 0.24-0.79 of the width off the middle. Read off the
            picture, like `min_baseline_share`.
    """

    enabled: bool = True
    min_setback_m: float = -2.0
    max_setback_m: float = 30.0
    max_lateral_m: float = 7.0
    min_height_m: float = 0.3
    max_height_m: float = 12.0
    max_yaw_deg: float = 45.0
    min_baseline_share: float = 0.4
    max_centre_offset: float = 0.3


@dataclass(frozen=True)
class CourtConfig:
    """Settings for finding the court's painted lines in a frame.

    Attributes:
        line_reach: Half-width, as a fraction of image width, of the
            "is this pixel brighter than both its neighbours" test that
            picks out painted lines. Must exceed the thickest line's
            half-thickness. A third of it is tried as well, for thin far
            lines crowded by another bright band.
        line_contrast: How much brighter (of 255) a line pixel must be than
            the pixels `line_reach` away on both sides.
        line_min_brightness: Luminance floor (of 255) for a line pixel.
        line_max_saturation: Largest max-minus-min colour channel spread
            (of 255) a line pixel may have; court lines are near-white.
        hough_threshold: Votes a Hough segment needs, as a fraction of image
            width.
        hough_min_length: Shortest segment kept, as a fraction of image
            width.
        hough_max_gap: Largest gap bridged inside one segment, as a fraction
            of image width.
        merge_angle_deg: Segments closer in angle than this may be the same
            line.
        merge_distance: ...and closer than this, as a fraction of the image
            diagonal, are merged into one line.
        transverse_max_angle_deg: A line within this many degrees of
            horizontal is a baseline/service-line candidate. Sidelines seen
            from a low camera are shallow (about 20 degrees on the real
            recording), so this cannot be generous.
        vanishing_tolerance: How close, as a fraction of the image diagonal,
            a line must pass to the sidelines' vanishing point to count as
            a sideline/centre-line candidate.
        max_transverse: Most baseline/service-line candidates searched.
        max_longitudinal: Most sideline/centre-line candidates searched.
        vanishing_hypotheses: Most vanishing points the sideline candidates
            are drawn from (`court.line_family_hypotheses`): the strongest,
            then the strongest among the steep lines left over, and so on.
            Trees, fences and a neighbouring court can outvote the court's
            own sidelines for the first; each point is searched and the
            placements compete on score as before. 1 restores searching
            only the strongest.
        min_focal: Shortest focal length, as a fraction of image width, a
            candidate fit may imply (see `court.plausible_camera`).
        max_focal: Longest focal length it may imply.
        max_axis_skew: Largest cosine of the angle between the court's two
            axes, as the implied camera sees them, before a candidate fit
            is discarded. 0 is a perfect right angle.
        max_axis_stretch: Largest ratio between the implied lengths of the
            court's two axes before a candidate fit is discarded.
        hit_tolerance: How close, as a fraction of the image diagonal, a
            projected template line must be to a line pixel to count as
            supported during the search.
        miss_penalty: Weight of an unsupported stretch of projected template
            line relative to a supported one. This is what stops a service
            line being accepted as a baseline: the lines that assignment
            predicts elsewhere are not there.
        line_weight_cap: In-frame length, as a fraction of image width, at
            which a template line counts fully toward a candidate's score.
            Longer lines count no more, so the score counts lines found
            rather than pixels.
        samples_per_line: Points sampled along each template line when
            scoring a candidate fit.
        min_support: Smallest fraction of the in-frame template that must
            lie on line pixels for a detection to be reported at all.
        max_runner_up: Largest score a *different* fit may reach, as a
            fraction of the best fit's, before the detection is called
            ambiguous and abandoned.
        distinct_fit: How far apart, as a fraction of the image diagonal,
            two fits must put some in-frame court keypoint for them to
            count as different.
        refit_band: Half-width, as a fraction of the image diagonal, of the
            strip of line pixels gathered around each projected template
            line when it is refitted.
        refit_iterations: Rounds of refit-lines-then-refit-homography.
        min_line_length: Shortest stretch of supported line, as a fraction
            of image width, accepted as a found template line.
        min_line_coverage: Smallest fraction of a template line's in-frame
            length that must be supported for it to count as found.
        paint_width_m: Width of a painted line, in metres, used to predict
            how thick it should look.
        thickness_ratio: A found line may be this many times thicker than
            predicted...
        thickness_slack_px: ...plus this many pixels, before it is rejected
            as not a painted ground line. This is what refuses the net tape
            when it sits where a far line should be.
        net_zone_pad: How far, as a fraction of the image diagonal, the
            predicted net-tape zone is grown before its pixels are barred
            from being read as painted line (see `court.net_tape_zone`).
        keypoint_margin: How far outside the frame, as a fraction of its
            width/height, a line intersection may fall and still be used.
        templates: Court templates tried, in order.
        camera: Where the camera may be for a placement to count at all
            (`CameraBounds`). Placements that put it anywhere else are
            dropped from the search before scoring, so they neither win
            nor make the right court look ambiguous as a runner-up, and
            the final fit is checked against them again
            (`calibrate.calibrate_frame`).
    """

    line_reach: float = 0.006
    line_contrast: float = 22.0
    line_min_brightness: float = 110.0
    line_max_saturation: float = 90.0
    hough_threshold: float = 0.03
    hough_min_length: float = 0.045
    hough_max_gap: float = 0.012
    merge_angle_deg: float = 2.0
    merge_distance: float = 0.004
    transverse_max_angle_deg: float = 12.0
    vanishing_tolerance: float = 0.02
    max_transverse: int = 9
    max_longitudinal: int = 9
    vanishing_hypotheses: int = 3
    min_focal: float = 0.3
    max_focal: float = 6.0
    max_axis_skew: float = 0.2
    max_axis_stretch: float = 1.33
    hit_tolerance: float = 0.003
    miss_penalty: float = 0.6
    line_weight_cap: float = 0.15
    samples_per_line: int = 16
    min_support: float = 0.5
    max_runner_up: float = 0.95
    distinct_fit: float = 0.03
    refit_band: float = 0.004
    refit_iterations: int = 3
    min_line_length: float = 0.03
    min_line_coverage: float = 0.35
    paint_width_m: float = 0.10
    thickness_ratio: float = 3.0
    thickness_slack_px: float = 2.5
    net_zone_pad: float = 0.001
    keypoint_margin: float = 0.35
    templates: tuple[str, ...] = ("doubles", "singles")
    camera: CameraBounds = field(default_factory=CameraBounds)


@dataclass(frozen=True)
class CalibrationConfig:
    """Settings for fitting and judging the image<->court homography.

    Attributes:
        ransac_threshold: RANSAC inlier distance, as a fraction of the image
            diagonal.
        min_points: Fewest correspondences a fit may be made from.
        min_inlier_fraction: Smallest share of the supplied correspondences
            that must agree with the fit.
        max_residual_px: Largest median reprojection residual accepted, as a
            fraction of the image diagonal.
        max_residual_m: Largest median reprojection residual accepted on the
            court plane, in metres.
        min_spread: Smallest ratio of the correspondences' minor to major
            extent (on either side) before they are called collinear.
        max_far_depth_m_per_px: Coarsest depth resolution at the far
            baseline, in metres of court per image pixel, still accepted.
            Past this the far end is a smear and the fit abstains.
        warn_far_depth_m_per_px: Depth resolution at the far baseline above
            which the fit is kept but carries a "raise the camera" warning.
        min_near_far_ratio: The near baseline must look at least this many
            times as long as the far one; otherwise the two ends were very
            likely labelled the wrong way round.
        frames_for_median: Frames blended (by per-pixel median, which
            removes the players) when calibrating from a video.
        median_span_seconds: Stretch of video those frames are spread over.
        max_line_bow_px: A found line straying further than this from the
            fitted court (`calibrate.line_bow_px`, pixels) is reported as
            lens distortion (or a camera that moved while the court was
            measured; the warning names both). Measured by the robustness
            bench on the reference recording, far lines excluded: at most
            1.9 px undistorted over five stretches at 1080p, 720p and
            540p; 4.8-5.9 px with mild barrel distortion (k1 = 0.06) and
            14-17 px with k1 = 0.12.
    """

    ransac_threshold: float = 0.004
    min_points: int = 4
    min_inlier_fraction: float = 0.6
    max_residual_px: float = 0.004
    max_residual_m: float = 0.25
    min_spread: float = 0.02
    max_far_depth_m_per_px: float = 1.0
    warn_far_depth_m_per_px: float = 0.15
    min_near_far_ratio: float = 1.0
    frames_for_median: int = 9
    median_span_seconds: float = 8.0
    max_line_bow_px: float = 4.0


@dataclass(frozen=True)
class ModelConfig:
    """Which learned models are used, and where their weights are kept.

    Attributes:
        person_model: Name of the pinned person-detector entry in
            `tracking.models.REGISTRY`.
        pose_model: Name of the pinned pose-model entry there.
        ball_model: Name of the learned ball model's entry there (Track
            B); used only when a learned ball detector is asked for.
        weights_dir: Folder weights are downloaded to and loaded from, or
            None for a per-user cache folder **outside the repository**
            (`tracking.models.default_weights_dir`). Weights are never
            committed.
        verify_checksum: Refuse weights whose SHA-256 differs from the
            pinned one (when the registry entry pins one).
    """

    person_model: str = "yolo11n"
    pose_model: str = "yolo11n-pose"
    ball_model: str = "ball-heatmap-v0"
    weights_dir: Path | None = None
    verify_checksum: bool = True


@dataclass(frozen=True)
class PlayerConfig:
    """Settings for finding, following and naming the two players.

    Attributes:
        stride: Run the person detector on every `stride`-th frame handed
            to the tracker; positions between are interpolated on request.
            12 on a 60fps recording is five detections a second. Measured
            on the real recording against detections every 6th frame,
            interpolating from every 12th is off by a median 3cm (near
            end) and 14cm (far end, where one pixel is 28cm) - so the
            detector's cost is halved for nothing that matters.
        detector_size: Longest image side, in pixels, the learned detector
            is run at. The far player is only tens of pixels tall at full
            size, so this cannot be small: at 640 the far player's
            confidence on the real recording was 0.58, at 960 0.75.
        min_confidence: Detections below this are discarded outright.
        high_confidence: Detections at or above this may start a track and
            are matched first; those between the two thresholds can only
            continue an existing track (the ByteTrack idea).
        match_iou: Smallest overlap, between a track's predicted box and a
            detection (both padded by `match_pad`), that links them.
        match_pad: Each box is grown by this fraction of its size before
            the overlap is measured, so a small, fast far player still
            overlaps their own last position.
        max_track_age_seconds: A track with no detection for this long is
            closed.
        min_track_hits: Detections a track needs before it may be chosen
            as a player.
        lateral_margin_m: How far outside the doubles sidelines a player's
            feet may be and still count as on this court. Neighbouring
            courts start roughly 3.7m out.
        behind_margin_m: How far behind a baseline a player's feet may be.
        net_band_m: A player whose feet are within this distance of the
            net keeps the end they were already at, so a net rush never
            reads as a change of ends.
        max_interpolation_seconds: Longest stretch between two detections
            of the same player that is bridged by interpolation; a longer
            one yields no position.
        foot_edge_margin: A box whose lower edge is within this fraction of
            the image height of the bottom of the frame has its feet cut
            off, and is flagged so.
        swap_settle_seconds: A player must have been at both ends, without
            a break, for this long before that arrangement is compared
            with the one before it. Players wander across the net during
            a changeover; only an arrangement that holds is judged.
        swap_absence_seconds: When no track was followed across, the
            previous arrangement must have gone unconfirmed for at least
            this long before a change of ends is concluded from
            appearance - players do not swap mid-rally.
        swap_margin: How much better (0..1 histogram similarity) the
            "they swapped" reading must match than the "they did not"
            reading before an end swap is recorded.
        appearance_bins: Hue and saturation bins of the appearance
            histogram.
        appearance_rate: How fast the appearance of a *new* arrangement
            follows its sightings while it settles (0..1 per detection).
        appearance_memory: Sightings a person's stored look at an end is
            a running mean over. Long on purpose - at five detections a
            second 600 is two minutes of play - so a few seconds of the
            players standing somewhere odd barely moves it.
        max_swap_candidates: Most judged arrangements kept in the log
            (`SwapCandidate`); the oldest are dropped beyond it.
        motion_width: Width the classic motion fallback detector works at.
        motion_learning_rate: How fast its background model follows the
            scene; a still player fades into it at this rate.
        motion_threshold: Luminance change (of 255) that counts as
            foreground for it.
        motion_min_height_m: Shortest thing, in metres at its own
            distance, it reports as a person.
        motion_max_height_m: Tallest.
        motion_min_area: Smallest foreground blob it considers, as a
            fraction of the (reduced) image area, when uncalibrated.
    """

    stride: int = 12
    detector_size: int = 960
    min_confidence: float = 0.1
    high_confidence: float = 0.35
    match_iou: float = 0.15
    match_pad: float = 0.5
    max_track_age_seconds: float = 1.5
    min_track_hits: int = 3
    lateral_margin_m: float = 3.0
    behind_margin_m: float = 8.0
    net_band_m: float = 1.0
    max_interpolation_seconds: float = 0.6
    foot_edge_margin: float = 0.01
    swap_settle_seconds: float = 6.0
    swap_absence_seconds: float = 5.0
    swap_margin: float = 0.15
    appearance_bins: tuple[int, int] = (12, 4)
    appearance_rate: float = 0.1
    appearance_memory: int = 600
    max_swap_candidates: int = 2000
    motion_width: int = 480
    motion_learning_rate: float = 0.02
    motion_threshold: float = 28.0
    motion_min_height_m: float = 0.9
    motion_max_height_m: float = 2.6
    motion_min_area: float = 0.0004


@dataclass(frozen=True)
class BallConfig:
    """Settings for finding ball candidates and linking them into a track.

    Lengths in pixels are fractions of the image width unless they say
    metres, in which case the calibration converts them.

    Attributes:
        change_threshold: How much (of 255) a pixel's "yellowness" must
            exceed both the frame before and the frame after to count as
            a moving ball-coloured thing.
        difference_seconds: How long before and after a frame the frames
            it is compared with are, when the detector is told the frame
            rate (4 frames at 60fps, 2 at 30fps). A far-court ball moves
            under a pixel a frame along the line of sight and must be
            given time to clear its own earlier position: on six rallies
            of the real 60fps recording, 4 frames instead of 2 raised the
            share of far-half frames with a ball position from 69% to 77%
            (near half: 87% to 89%; measured before `min_blob_ratio`
            existed, which took the neighbouring court's ball back out).
        difference_frames: The same spacing in frames, used only when the
            detector is not told the frame rate.
        ball_diameter_m: A tennis ball's diameter.
        size_slack: A candidate may be this many times longer than the
            ball should look (motion blur stretches it).
        min_blob_ratio: Smallest a moving-pixel blob is taken to be, in
            ball diameters. Differencing, blur and the lens smear the ball:
            over every segment that was the real ball on four rallies of
            the real recording the blob was a median 1.7 to 6 times the
            smallest the ball could look along its line of sight, while
            the neighbouring court's ball - further away than this court's
            space reaches along that line - came out at 0.76 to 0.94.
        resolved_ball_px: Width in pixels at which the ball is taken to be
            fully resolved, so that `min_blob_ratio` applies in full; at
            half this width or less only "no smaller than the ball" is
            asked. Real far-baseline balls on the recording are 2.5px
            wide and leave blobs of as little as 2px.
        size_tolerance: How far off (as a ratio) a candidate's size may be
            from anything a ball above this court could look like before
            its score reaches zero.
        max_blob: Largest candidate extent looked at, as a fraction of
            image width.
        min_blob_px: Smallest candidate area, in pixels.
        max_candidates: Candidates kept per frame, best first. More than
            one, always: the tracker, not the detector, decides.
        court_margin_m: How far behind each baseline the space a ball in
            play can be in reaches.
        side_margin_m: How far beside the doubles sidelines it reaches.
            Kept small: the neighbouring court starts about 3.7m out.
        flight_height_m: How far above the court it reaches. A lob goes
            well above 6m, and a ceiling that low made a real lob on the
            recording look too small for its line of sight.
        clutter_block: Side, in pixels, of the blocks the "always moving"
            map is kept at.
        clutter_decay: Per-frame decay of that map (swaying trees, a
            flapping windscreen).
        clutter_limit: A block whose decayed movement count is above this
            is ignored.
        player_box_weight: Factor applied to the score of a candidate
            inside a player's box - a limb or racket far more often than
            the ball. 0 discards such candidates altogether.
        player_box_pad: A player's box is grown on every side by this
            fraction of its height before that test, to take in the arm
            and racket.
        max_speed_mps: Fastest a ball is allowed to travel. A step
            implying more is an impossible jump and is never linked.
        speed_slack: Allowance on that bound for the airborne ball being
            nearer the camera than the ground at its image row.
        max_step: The same bound without a calibration, as a fraction of
            image width per second.
        min_step: Slowest movement, as a fraction of image width per
            second, a seed pair may show: slower is scenery, not a ball.
        gate: Radius within which a detection may continue a track, as a
            fraction of image width, before the speed-dependent part.
        gate_speed_factor: The gate grows by this fraction of the track's
            current per-frame displacement.
        follow_gain: While a path is being grown, how far (0..1) its
            position estimate moves toward each detection.
        velocity_gain: ...and how far its velocity estimate does.
        max_gap_seconds: Longest run of frames with no detection that is
            bridged (tagged `interpolated`). A longer silence ends the
            segment and is reported as unknown - never filled.
        min_segment_frames: Fewest measured detections a segment needs.
        min_segment_score: Least evidence (sum of detection scores,
            discounted by roughness) a segment needs to be kept at all.
        max_roughness: A segment whose detections sit, on average, further
            than this fraction of the gate from where smooth motion
            predicted them is jitter, not flight.
        min_travel: Least distance, as a fraction of image width, a
            segment must cover end to end; a twitching leaf does not.
        process_noise: Acceleration the filter allows, as a fraction of
            image width per second squared.
        measurement_noise: Detection jitter, as a fraction of image width.
        smoothness_weight: How strongly a segment's score is reduced by
            its residual from smooth motion.
        colour_weight: Share of a candidate's look that comes from being
            ball-coloured. The look is then multiplied by how well its
            size fits (`ball.FlightVolume.size_fit`).
        contrast_weight: Share that comes from how strongly it changed.
        weak_coverage: Coverage below which `BallQuality.weak` is True.
        weak_confidence: Mean confidence below which it is True. The
            classic detector's confidence is a score, not a probability:
            on six rallies of the real recording that were mostly tracked
            correctly its mean was 0.37 to 0.46, so the floor sits below
            that range rather than at a "50%" it does not mean. Revisit
            when a learned detector with calibrated confidence exists.
        scene_sample_stride: Every this-many-th frame feeds the scene
            brightness and colour summary.
        heatmap_threshold: Smallest heatmap value (0..1) a learned
            detector's peak needs to become a candidate.
        extend_backward: After the paths are chosen, grow each one
            backward in time from its own later motion (offline: it uses
            future frames), over the frames since the previous chosen
            path. Adds only detections that fit; never fills a gap
            longer than `max_gap_seconds`.
        extend_stops_at_players: The backward growth stops at the first
            detection inside a player's (padded) box - where a flight most
            likely began with a hit.
    """

    change_threshold: float = 22.0
    difference_seconds: float = 0.067
    difference_frames: int = 2
    ball_diameter_m: float = 0.067
    size_slack: float = 4.0
    min_blob_ratio: float = 1.5
    resolved_ball_px: float = 6.0
    size_tolerance: float = 1.5
    max_blob: float = 0.03
    min_blob_px: int = 2
    max_candidates: int = 10
    court_margin_m: float = 4.0
    side_margin_m: float = 1.5
    flight_height_m: float = 10.0
    clutter_block: int = 4
    clutter_decay: float = 0.97
    clutter_limit: float = 6.0
    player_box_weight: float = 0.25
    player_box_pad: float = 0.15
    max_speed_mps: float = 70.0
    speed_slack: float = 2.0
    max_step: float = 3.0
    min_step: float = 0.02
    gate: float = 0.006
    gate_speed_factor: float = 0.6
    follow_gain: float = 0.85
    velocity_gain: float = 0.5
    max_gap_seconds: float = 0.1
    min_segment_frames: int = 5
    min_segment_score: float = 2.5
    max_roughness: float = 0.5
    min_travel: float = 0.02
    process_noise: float = 4.0
    measurement_noise: float = 0.0015
    smoothness_weight: float = 1.0
    colour_weight: float = 0.6
    contrast_weight: float = 0.4
    weak_coverage: float = 0.5
    weak_confidence: float = 0.25
    scene_sample_stride: int = 30
    heatmap_threshold: float = 0.5
    extend_backward: bool = False
    extend_stops_at_players: bool = True


@dataclass(frozen=True)
class HeatmapConfig:
    """How the learned ball model (Track B) is run on a CPU.

    The model costs far more per frame than the classic detector, so it is
    run on less: frames reduced to its own input size before it sees them,
    a region of the picture rather than all of it, and - optionally - only
    every few frames until it finds something. Every setting is written
    into the detector's provenance name (`ball.HeatmapBallDetector.name`),
    so checkpoints made under one setting are never resumed under another.

    Attributes:
        input_size: (width, height) the model was trained at. Frames are
            reduced to it with area averaging, exactly as the training
            frames were, before the model sees them - which also spares it
            the full-size tensor.
        region: "frame" runs the model on the whole (reduced) picture;
            "far" only on the part where a ball over the far half of the
            court, up to `region_height_m`, can appear - the end the
            classic detector misses. Falls back to the whole picture when
            there is no calibration or the camera cannot be recovered.
        region_height_m: How high above the far half the region reaches.
        region_margin_px: Pixels (of the full frame) added around the region.
        stride: With nothing found recently, the model is run on every
            `stride`-th frame only. 1 runs it on every frame. Each such
            probe looks `stride - 1` frames ahead of the frame being
            judged, so once a probe finds a ball the frames since the last
            probe are still run: nothing between probes is lost.
        dense_seconds: After any frame where the model found a candidate,
            it is run on every frame for this long.
        merge_px: In the hybrid detector, a learned and a classic
            candidate closer than this (full-frame pixels) are taken to be
            the same thing and kept once, at the learned position, with
            the higher score.
        threads: CPU threads the model's library (torch, onnxruntime) may
            use, or None to leave its default.
        contract: "v1" for a model that maps three frames to one heatmap
            (`ball-heatmap-v1`, `ball-heatmap-v2-compat`); "v2" for
            `ball-heatmap-v2`, which answers all three frames of a window in
            one pass with peaks, from a whole-picture "coarse" stage and a
            far-court "fine" stage (`ball.HeatmapV2Detector`). Under "v2",
            `region` "frame" runs both stages and "far" the fine stage
            alone, and `stride` must be 1.
        fine_scale: v2 only: the far-court crop is cut from the full frame
            and reduced by this factor - the scale the fine stage was
            trained at.
        background_frames: v2 only: how many stored frames the running
            median background picture is made from.
        background_every_s: v2 only: seconds between stored frames.
    """

    input_size: tuple[int, int] = (512, 288)
    region: str = "frame"
    region_height_m: float = 6.0
    region_margin_px: int = 24
    stride: int = 1
    dense_seconds: float = 0.5
    merge_px: float = 8.0
    threads: int | None = None
    contract: str = "v1"
    fine_scale: float = 0.75
    background_frames: int = 15
    background_every_s: float = 1.0

    def tag(self) -> str:
        """A short description of the settings, for provenance names.

        Returns:
            e.g. "512x288 far(6m) stride 4 dense 0.5s", or under the v2
            contract "v2 512x288+fine(6m x0.75) bg 15x1s".
        """
        width, height = self.input_size
        if self.contract == "v2":
            fine = f"fine({self.region_height_m:g}m x{self.fine_scale:g})"
            stages = fine if self.region == "far" else f"{width}x{height}+{fine}"
            background = f"bg {self.background_frames}x{self.background_every_s:g}s"
            return f"v2 {stages} {background}"
        where = "frame" if self.region == "frame" else f"{self.region}({self.region_height_m:g}m)"
        text = f"{width}x{height} {where}"
        if self.stride > 1:
            text += f" stride {self.stride} dense {self.dense_seconds:g}s"
        return text


@dataclass(frozen=True)
class EventConfig:
    """Settings for turning the ball's track into hits, bounces and shots.

    Lengths are metres on the court, pixel lengths fractions of the image
    width, and times seconds.

    Attributes:
        fit_seconds: Stretch of track fitted on each side of a frame when
            the velocity before and after it are compared.
        min_fit_points: Fewest positions such a fit needs.
        min_kink_mps: Smallest change of velocity, in metres per second on
            the ground at that image row, that counts as a kink. A ball
            dropped from 0.4m changes its vertical speed by about 5 m/s
            when it bounces; less than this is tracking wobble.
        min_kink_ratio: The change must also be at least this fraction of
            the ball's own speed there - a fast ball's image speed drifts
            smoothly with perspective, and that drift is not an event.
        kink_separation_seconds: Two kinks closer than this are one.
        confusion_fraction: A ball segment at least this much inside a
            player's box is taken to be their racket or hand, not the
            ball, and is left out of the trajectory.
        max_junction_seconds: Longest unseen stretch between two segments
            across which their paths are extended to look for the one
            event - a hit or a bounce - that joins them. Across a longer
            one nothing is placed in the gap: the later segment is an
            appearance, and a bounce in the gap is not reported.
        max_lookback_seconds: How far back, at most, the path of a ball
            that appears mid-flight is followed to find when it left a
            player.
        junction_miss: How far apart, as a fraction of image width, the
            two extended paths may pass and still count as meeting...
        junction_miss_seconds: ...plus this many seconds of the ball's own
            speed there.
        reach_m: How far from a player's box, in metres at their own
            distance, the ball may be and still be within reach of their
            racket.
        player_lookup_seconds: When the players' track has no position at
            a moment, a detection at most this far away in time is used.
        min_flight_seconds: Least time between one player's hit and the
            other's.
        rehit_seconds: Least time between two hits by the same player
            with no hit by the other seen in between.
        max_return_seconds: Longest time after a hit in which the other
            player's hit still counts as a return of it.
        max_exchange_seconds: Two hits by one player no further apart than
            this, with no hit by the other seen between them, mean the
            other player's hit was missed; it is added, tagged inferred.
        min_exchange_seconds: ...and no closer than this. The ball has to
            reach the other player and come back: on the real sheet the
            same player's consecutive rally shots are never under 1.55s
            apart and 99% are over 2.25s. Of the hits inferred across a
            shorter interval on the real recording, 1 of 22 under 2.0s
            sat within 0.6s of any shot the sheet has at that end.
        max_discards_kept: Most discarded kinks whose reason is kept per
            stretch (`events.KinkDiscard`); beyond it only the count
            grows.
        visit_gap_seconds: Events within reach of one player and no
            further apart than this belong to one visit of the ball, in
            which at most one is the hit.
        min_hit_mps: How hard a kink near a player must be to be their
            hit: the smaller of the change in the ball's image velocity
            and the speed it leaves at, in metres per second at the
            player's own distance.
        ball_diameter_m: A tennis ball's diameter.
        min_size_ratio: The ball's blob must look at least this many times
            as wide as a ball at a player's distance would, to be within
            that player's reach...
        max_size_ratio: ...and at most this many times. On the real
            recording a ball at the near player looked 0.9 to 1.9 times
            the expected width and one at the far player 0.7 to 2.0,
            while a far-court ball seen "at" the near player in the
            picture looked 0.25 to 0.5 times it.
        ground_level_m: A ball no more than this far above the far
            player's feet in the image is on the ground in front of them.
        bounce_sideways: Largest sideways change of image velocity, as a
            fraction of the vertical change, a bounce may show.
        bounce_reversal: A kink that reverses the ball's sideways image
            motion, with more than this fraction of the vertical change on
            both sides, is not a bounce.
        bounce_min_keep: A ball leaving a bounce moves at least this
            fraction as fast, in the image, as it arrived.
        bounce_margin_m: How far outside the doubles court a bounce may
            lie and still be reported (and called out).
        pixel_sigma: Uncertainty of the ball's position at a bounce, as a
            fraction of image width, before it is turned into metres.
        bounce_floor_m: Uncertainty every bounce position carries however
            fine the pixels are, added in quadrature: the frame at which
            the path turns is not exactly the contact, and the ball's
            centre is not on the ground. On the real recording near-end
            bounces differed from the SwingVision sheet by a median 0.5m
            where the pixels alone would allow 0.2m.
        call_sigmas: A bounce is called in or out only when it is at
            least this many uncertainties from the nearest line.
        net_stop_ratio: A ball that keeps less than this fraction of its
            image speed, in front of the net, has hit it.
        net_pad: The net's outline is grown by this fraction of image
            width for that test.
        tape_pad: The net's white tape is grown by this fraction of image
            width - about a ball's radius at that distance - when asking
            whether a kink sits on it. A kink there is ignored.
        min_net_approach_mps: Slowest a ball must have been moving for a
            stop to count as hitting the net.
        audio_window_seconds: A sharp sound this close to a hit's
            estimated time (after allowing for its travel) is taken to be
            that hit and confirms it.
        audio_retime_seconds: Such a sound also replaces the hit's time
            when the picture's own estimate is less certain than this.
        audio_min_strength: Weakest sound onset used, in units of the
            recording's 99th-percentile onset. Near-end hits on the real
            recording were 0.8 to 3.0; far-end hits mostly 0.3 to 0.8,
            no louder than footsteps and the neighbouring court.
        audio_separation_seconds: Two onsets closer than this are one.
        speed_of_sound_mps: Speed of sound.
        max_speed_mph: An average shot speed above this is not reported.
        min_speed_seconds: Shortest contact-to-bounce time a speed is
            computed over.
        inferred_confidence: Confidence given to a result concluded from
            what happened next rather than seen.
        court: Lines shots are judged against: "singles" or "doubles".
        toward_camera_needs_far: A seen kink (or junction) that sends the
            ball down the picture from the near player, below the horizon,
            is given no strength as their hit - it looks like a ball coming
            toward the camera - *unless*, with this on, the ball is then
            seen at the far end (a kink within the far player's reach, or a
            bounce on the far half). Off restores the unconditional zero.
            On the 2026-08-21 recording the zero discarded 9 of the 12
            near-end shots missed as "not hard enough" (real returns,
            serve+1 shots, a volley, rally balls) and 54 of 131 such
            discards match-wide had strength 0. A bounce-like kink keeps
            the zero either way. See `events._choose`.
        toward_camera_far_seconds: ...seen at the far end within this many
            seconds of the kink: long enough for a ball to cross to the
            far player, short of the next point.
        serve_replaces_appearance: A seen, serve-like kink refused as too
            soon (under `rehit_seconds`) after a hit accepted for the same
            player - usually an *appearance* - replaces that hit when the
            kink opens play (`serve_quiet_seconds`): the earlier one was
            likely the toss or a bounce before the serve. On the
            2026-08-21 recording the too-soon rule rejected 6 of the 9
            missed near first serves, 0.6-0.9s after such a hit (5 of the
            6 an appearance, 1 a kink). See `events._serve_replaces` for
            every condition. **Off by default** (owner, 2026-12-06):
            restaged on four recordings it recovered no export serve on the
            two full matches and also fired at the far end.
        serve_quiet_seconds: The serve-like kink must follow at least this
            long with no other hit (`SegmentConfig.serve_quiet_seconds`
            reads serves the same way).
        serve_behind_m: The server's feet must be no further inside their
            baseline than this (`StrokeConfig.serve_behind_m`).
        serve_replace_after_seconds: The serve-like kink must come at
            least this long after the hit it replaces: toss to contact took
            0.6-0.9s in every measured case, while a wobble in a real
            serve's own flight comes within a few tenths of a second.
    """

    fit_seconds: float = 0.17
    min_fit_points: int = 4
    min_kink_mps: float = 4.5
    min_kink_ratio: float = 0.35
    kink_separation_seconds: float = 0.12
    confusion_fraction: float = 0.9
    max_junction_seconds: float = 0.25
    max_lookback_seconds: float = 0.5
    junction_miss: float = 0.02
    junction_miss_seconds: float = 0.08
    reach_m: float = 1.2
    player_lookup_seconds: float = 1.0
    min_flight_seconds: float = 0.3
    rehit_seconds: float = 1.0
    max_return_seconds: float = 3.5
    max_exchange_seconds: float = 4.5
    min_exchange_seconds: float = 2.2
    max_discards_kept: int = 5000
    visit_gap_seconds: float = 1.0
    min_hit_mps: float = 1.0
    ball_diameter_m: float = 0.067
    min_size_ratio: float = 0.7
    max_size_ratio: float = 3.0
    ground_level_m: float = 0.25
    bounce_sideways: float = 0.8
    bounce_reversal: float = 0.15
    bounce_min_keep: float = 0.3
    bounce_margin_m: float = 4.0
    pixel_sigma: float = 0.001
    bounce_floor_m: float = 0.3
    call_sigmas: float = 1.0
    net_stop_ratio: float = 0.3
    net_pad: float = 0.004
    tape_pad: float = 0.001
    min_net_approach_mps: float = 3.0
    audio_window_seconds: float = 0.06
    audio_retime_seconds: float = 0.05
    audio_min_strength: float = 1.0
    audio_separation_seconds: float = 0.08
    speed_of_sound_mps: float = 343.0
    max_speed_mph: float = 160.0
    min_speed_seconds: float = 0.1
    inferred_confidence: float = 0.5
    court: str = "singles"
    toward_camera_needs_far: bool = True
    toward_camera_far_seconds: float = 2.5
    serve_replaces_appearance: bool = False
    serve_quiet_seconds: float = 4.0
    serve_behind_m: float = 0.6
    serve_replace_after_seconds: float = 0.4


@dataclass(frozen=True)
class StrokeConfig:
    """Settings for naming each hit's stroke from the hitter's pose.

    Attributes:
        handedness: The hand each person plays with, "right" or "left",
            as (person, hand) pairs for "A" - whoever was at the near end
            when tracking began - and "B". **An assumption until intake
            asks**: a wrong value swaps every forehand and backhand of
            that player.
        window_before: Pose is estimated on frames from this long before
            a hit...
        window_after: ...to this long after it. Mostly before: which side
            the racket hand is on is read from the backswing and swing,
            not the follow-through.
        pose_frames: How many frames inside that window are looked at.
        pose_size: Longest side, in pixels, the hitter's crop is scaled
            to for the pose model.
        crop_pad: The hitter's box is grown by this fraction of its size
            before cropping, to take in the racket arm.
        min_keypoint_confidence: A keypoint below this is treated as not
            seen.
        min_player_height: A hitter whose box is shorter than this
            fraction of the image height is too small for pose to mean
            anything; their strokes are judged without it. The far
            player on the real recording is about 0.08 and pose there
            was still usable.
        serve_behind_m: A serve is hit from no further inside the
            baseline than this.
        serve_quiet_seconds: A serve follows at least this long with no
            hit by the other player.
        overhead_margin: Contact counts as overhead when the hitting
            wrist is above the head by at least this fraction of the
            shoulder-to-hip length - and as *not* overhead when the ball
            was at least this fraction of the box's height below its top.
        volley_line_m: A volley is hit from no further from the net than
            the service line plus this.
        side_margin: The hitting wrist (or the ball) must be this
            fraction of the hitter's box height to one side of the body's
            centre before a forehand or backhand is named.
        min_confidence: A stroke scored below this is reported as
            `unknown`.
        path_before: The ball's image positions from this long before a
            hit are handed to a stroke classifier (`HitContext.ball_path`)...
        path_after: ...to this long after it. Only the learned classifier
            reads them; the rules do not.
    """

    handedness: tuple[tuple[str, str], ...] = (("A", "right"), ("B", "right"))
    window_before: float = 0.3
    window_after: float = 0.1
    pose_frames: int = 6
    pose_size: int = 320
    crop_pad: float = 0.35
    min_keypoint_confidence: float = 0.4
    min_player_height: float = 0.05
    serve_behind_m: float = 0.6
    serve_quiet_seconds: float = 4.0
    overhead_margin: float = 0.25
    volley_line_m: float = 0.5
    side_margin: float = 0.08
    min_confidence: float = 0.4
    path_before: float = 0.5
    path_after: float = 0.5


@dataclass(frozen=True)
class StrokeModelConfig:
    """Which stroke classifier names the hits, and how the learned one is trained.

    Strokes are named after the chunks are tracked, so nothing here is part
    of a checkpoint's settings fingerprint: switching classifier needs only
    a re-stage.

    Attributes:
        classifier: "rules" (`strokes.RuleStrokeClassifier`), "learned"
            (`stroke_model.LearnedStrokeClassifier`) or "hybrid"
            (`stroke_model.HybridStrokeClassifier`). The library default is
            the rules; `scripts/track_match.py` asks for the hybrid unless
            told otherwise, falling back to the rules when no pinned model
            file is installed.
        model: The learned model's entry in `tracking.models.REGISTRY`:
            "stroke-logreg-v2" (trained on the train recording, 2026-08-18
            part 1). "stroke-logreg-v1" was trained on a test recording and
            is loadable by name only.
        threshold: Least calibrated probability at which the learned model
            names a stroke; None for the threshold stored in the model file
            (chosen at training time by blocked cross-validation).
        hybrid_policy: How the hybrid combines the two (see
            `stroke_model.HybridStrokeClassifier`): "groundstrokes" (the
            rules keep Serve and Overhead, which segmentation reads; the
            learned model names forehand / backhand elsewhere),
            "learned_first" or "rules_first". "learned_first" agreed with
            the reference most per shot on the 2026-08-21 match but lost 9
            of 127 points at segmentation, so "groundstrokes" is the
            default.
        l2: Ridge penalty of the logistic regression, on standardised
            features.
        folds: Contiguous time blocks used for blocked cross-validation.
        test_fraction: The last part of the match, by time, held out from
            training altogether for the reported comparison.
        target_agreement: The threshold is the lowest at which the model's
            cross-validated agreement with the reference, over the strokes
            it names, reaches this. At 0.95 the one match there is never
            abstained; 0.97 keeps "Unclear" for the few shots it is unsure
            of (6 of 157 held out).
        tolerance: Pairing tolerance between a tracker hit and a reference
            row, seconds - as `scripts/eval_tracker.py`.
        serve_tolerance: The same for serves, whose contact is harder to
            time.
    """

    classifier: str = "rules"
    model: str = "stroke-logreg-v2"
    threshold: float | None = None
    hybrid_policy: str = "groundstrokes"
    l2: float = 1.0
    folds: int = 5
    test_fraction: float = 1 / 3
    target_agreement: float = 0.97
    tolerance: float = 0.15
    serve_tolerance: float = 0.3


@dataclass(frozen=True)
class SegmentConfig:
    """Settings for splitting the shots into serve attempts and points.

    Every time below was measured on the one real export available (the
    2026-08-21 sheet, 683 shots): hits inside a point are at most 4.9s
    apart (99% within 3.5s); a first-serve fault and its second serve are
    5.6-34s apart (median 9.2s, 90% within 16.5s), while consecutive points
    are at least 8.9s apart (median 30.6s); a server's feet are within
    1.02m of the centre mark on every one of 174 serves, a returner's at
    least 1.2m from it on all but a few.

    Attributes:
        rally_gap_seconds: Hits further apart than this are in different
            rallies.
        serve_quiet_seconds: A serve follows at least this long without a
            confident hit by the other player.
        quiet_breaker_confidence: A hit by the other player below this
            confidence does not break the quiet. The events stage infers a
            hit at 0.2 when the server's own ball-bounce before serving
            looks like "the ball went and came back"; that must not cost
            the real serve its quiet.
        serve_behind_near_m: The near server's feet are no further inside
            the baseline than this.
        serve_behind_far_m: The same at the far end, wider because a far
            footpoint is a metre-scale estimate (0.28m of depth per pixel
            on the real recording).
        serve_max_x_m: The server's feet are no further than this from the
            centre line - which tells a serve from a return hit after a
            serve nobody saw.
        serve_strokes: Stroke labels a serve may carry. A serve is struck
            overhead, so an `Overhead` after a quiet spell from behind the
            baseline is a serve; a named forehand or backhand is not.
        serve_lead_hits: A serve is preceded, inside its rally (since the
            last silence or the other player's last confident hit), by at
            most this many hits: the pre-serve bounce and the weak "return"
            inferred from it. More means a rally is going on - its weak
            inferred hits are real returns, timed badly.
        serve_cluster_seconds: Serve candidates by the same player this
            close together, with no confident hit by the other player
            between, are one serve: the strongest is kept. The ball bounced
            before serving is taken for a hit on the real recording.
        second_serve_max_seconds: A serve attempt by the same server from
            the same side within this long of the one before makes that
            one a fault (or a let). The side decides, not the time: by
            the rules the next *point* is served from the other side. The
            limit only guards against a misread side, and is set at the
            sheet's longest fault-to-second-serve gap (34s) - at 20s a
            fault 20.8s before its second serve went unfolded.
        second_serve_unzoned_seconds: The same when either serving side is
            unknown - shorter, since only the time is left to go on.
        replay_fold_seconds: A rally whose serve was not seen, followed
            by the same server serving from the same side within this
            long of its last hit, is not a point of its own: by the rules
            the next *point* is served from the other side, and this is
            too short for a whole point to have been played and missed
            in between (consecutive points are at least 8.9s apart on the
            sheet, so a missed one needs twice that). Whether it was a
            fault hit back, a let or a replayed point is not known.
        bounce_before_serve_sides: Ends where a serve is seen well enough
            that a lone "serve" the stroke classifier did not see struck
            as one, followed by a serve from the same side, is taken for
            the server bouncing the ball or walking in with it - not a
            fault. Only the camera's end: far-end strokes are rarely
            named at all. On the real recording all ten such attempts
            were this, and no real near-end fault was.
        played_on_hits: An attempt served again from the same side, in
            which at least this many confident hits followed the serve,
            was played on: a fault knocked back and forth, a let, or a
            point replayed - the tracker cannot tell which, so it is not
            counted as a first-serve fault.
        min_unserved_hits: A rally with no serve seen is taken for a point
            (whose serve was missed) only with at least this many hits by
            both players; anything less is play between points.
        match_start: Seconds on the video's clock before which play is
            warm-up and never a point. None: no warm-up is assumed.
        zone_doubt_m: When the server's feet are within this of the centre
            line - or were not seen - a seen serve bounce decides the
            serving side instead (a serve lands diagonally opposite).
        return_delay_seconds: How long before a return its serve was
            struck, for a serve inferred from the return: the sheet's
            median (90% of returns came 1.0-1.6s after the serve).
        standing_lookup_seconds: When the players' track has no position
            at a moment, a detection at most this far away in time says
            where that player stood.
        receiver_max_inside_m: A receiver stands at their baseline. A
            player seen further inside it than this when a "serve" was
            struck was not receiving, so it was not a serve; and a rally
            with no serve seen whose first hit was struck from further
            inside than this did not start with a return. Two metres
            allows a receiver stepping in on a weak second serve plus the
            metre a far footpoint can be off.
        serve_max_behind_m: A server stands at the baseline, not this far
            behind it.
        audible_serve_sides: Ends a serve is reliably *heard* from. Only
            the camera's end: far-end strikes are no louder than the
            neighbouring court.
        unseen_serve_sound_window: (latest, earliest) seconds before a
            rally's first seen hit in which the strike of its unseen
            serve must be heard, when the server is at an audible end.
            Wider than the sheet's 1.0-1.6s because the return's own time
            is an estimate.
        unseen_serve_min_strength: Weakest onset that counts as that
            strike, on `EventConfig.audio_min_strength`'s scale.
    """

    rally_gap_seconds: float = 5.0
    serve_quiet_seconds: float = 4.0
    quiet_breaker_confidence: float = 0.4
    serve_behind_near_m: float = 0.6
    serve_behind_far_m: float = 2.0
    serve_max_x_m: float = 1.8
    serve_strokes: tuple[str, ...] = ("Serve", "Overhead", "unknown")
    serve_lead_hits: int = 2
    serve_cluster_seconds: float = 4.0
    second_serve_max_seconds: float = 35.0
    second_serve_unzoned_seconds: float = 12.0
    replay_fold_seconds: float = 15.0
    bounce_before_serve_sides: tuple[str, ...] = ("near",)
    played_on_hits: int = 3
    min_unserved_hits: int = 2
    match_start: float | None = None
    zone_doubt_m: float = 1.0
    return_delay_seconds: float = 1.14
    standing_lookup_seconds: float = 1.5
    receiver_max_inside_m: float = 2.0
    serve_max_behind_m: float = 3.0
    audible_serve_sides: tuple[str, ...] = ("near",)
    unseen_serve_sound_window: tuple[float, float] = (0.8, 2.5)
    unseen_serve_min_strength: float = 1.0


@dataclass(frozen=True)
class EndsConfig:
    """Settings for checking changes of ends against the serving pattern.

    Not part of what a chunk's output depends on: changing these needs no
    re-tracking, only a re-stage.

    Attributes:
        min_run_points: A run of points served from one end is judged
            only when it has at least this many points (faults folded
            into their point are not counted) and both players served in
            it - one game can run to eight points or more at deuce, but it
            has one server. Eight is the fewest points two games can have,
            and far more than one turn of serve in a tiebreak (two points)
            - a rule of the game, not a fitted number.
        min_changeover_seconds: A break shorter than this is not where
            the players changed ends: walking round the net alone takes
            about this long. (On the real recording every change of ends
            sat in a break of 83s or more.)
        lean_margin: The appearance margin (`players.SwapCandidate`)
            above which the players' look counts as leaning toward a
            change, when the rules call for one. 0.10: a clear lean, two
            thirds of the way to `PlayerConfig.swap_margin` (0.15), which
            appearance alone still needs; a margin near zero is noise, and
            the rules call for a change only where a run is miscounted as
            often as where one was missed.
        candidate_grace_seconds: An arrangement judged up to this long
            after a break ended is evidence about that break (it settles
            a few seconds into the next point).
        first_change_margin: Before the tracker has recorded any change
            of ends, nobody has been seen at the other end, so "they
            changed" can only be scored against how each person looked
            at the *other* end, while "they stayed" is scored at the same
            end (`SwapCandidate.same_end` False). By the similarities
            measured in `players` (same person across ends 0.33-0.45,
            same end 0.61-0.70, the other person 0.17-0.32) a real change
            judged that way scores a margin of about 0.0 to +0.28 and no
            change about -0.3 or less, so the tracker's own 0.15 misses
            many first changes. Such an arrangement - tracks not seen to
            stay, after a break long enough to change ends - is taken
            for the first change when its margin is over this: 0.0, the
            "changed" reading winning despite its handicap. Logged on the
            four recordings: first changes +0.02, +0.05, +0.10, +0.55;
            arrangements that were not changes -0.24 to -0.76.
    """

    min_run_points: int = 8
    min_changeover_seconds: float = 30.0
    lean_margin: float = 0.10
    candidate_grace_seconds: float = 20.0
    first_change_margin: float = 0.0


@dataclass(frozen=True)
class AssembleConfig:
    """Settings for turning segmented shots into `RawShotRow`s.

    Attributes:
        confident_hit: A hit seen or bridged (not inferred) at least this
            confident counts as "tracked with confidence" in the coverage
            note.
        center_line_m: A rally shot hit with the feet this close to the
            centre line is in the sheet's `center_line` zone. Serves never
            are: the sheet names them by the side served from.
        unknown_stroke: What is emitted for a stroke the classifier could
            not name with any confidence. Not one of SwingVision's
            strokes, on purpose: the review screens show it to a person,
            and a made-up "Forehand" would be read as a finding.
        far_weak_ratio: The far-end note is given when the far end has
            fewer than this share of the near end's confident hits.
        unseen_net_sides: Ends whose player's last shot may be called
            "into the net" with confidence when the ball was simply not
            seen to arrive: only the far end, because a ball struck there
            has to turn up in the near half, which the camera sees well.
            A ball struck at the near end that is "not seen to arrive"
            at the far end proves nothing - it is lost there about half
            the time. Measured against the reference export on the real
            recording: 6 of 6 such far-end calls agreed, 2 of 6 near-end.
    """

    confident_hit: float = 0.4
    center_line_m: float = 0.1
    unknown_stroke: str = "Unclear"
    far_weak_ratio: float = 0.6
    unseen_net_sides: tuple[str, ...] = ("far",)


@dataclass(frozen=True)
class LandingConfig:
    """Settings for estimating an unseen landing from the ball's flight (`landing`).

    Used only where no bounce was seen past the net. Not part of what a
    chunk's output depends on: changing it needs only a re-stage.

    Attributes:
        enabled: Estimate landings at all.
        samples: Refits drawn to measure the estimate's spread
            (randomise-then-optimise: each refit perturbs the image track
            by its noise, the priors by their width and the drag within
            its range).
        max_flight_seconds: Longest stretch after the hit the track is
            read over, and the longest a flight is followed for.
        pixel_sigma: The smallest one-standard-deviation error assumed
            for a tracked ball position, pixels.
        contact_pixel_sigma: The same for the ball's position at the hit.
        min_observations: Fewest tracked positions a fit needs.
        min_span_seconds: Shortest stretch of flight a fit needs.
        max_rms_px: A fit whose positions miss the track by more than
            this (root mean square, pixels) is not used.
        outlier_sigmas: A position further than this many standard
            deviations from the fitted flight is not part of it.
        iterations: Least-squares iterations for the best fit.
        sample_iterations: ...for each refit.
        drag: Quadratic drag constant rho * Cd * A / (2m), 1/m, for a
            regulation ball at Cd 0.55.
        drag_range: Factors the drag is drawn between for each refit.
        rally_contact_m: (mean, sd) of a groundstroke's contact height.
        serve_contact_m: (mean, sd) of a serve's contact height.
        contact_place_m: Sd of the contact's court position about the
            hitter's feet, metres.
        spin_accel: (mean, sd) of the extra vertical acceleration spin
            gives, m/s^2 (negative: topspin dips the ball). Measured on
            the real recording by fitting flights with their seen bounce
            in view (196 shots): median -0.4, sd 1.7-2.5 by end and stroke.
            Measured on the one match the estimates were then checked on,
            so the check is not fully independent of it.
        step_seconds: Integration step; at 1/60s the flight's positions
            differ from a 1/480s integration by well under a centimetre.
        restitution: (mean, sd) of the bounce's vertical coefficient of
            restitution.
        grip: (mean, sd) of the share of horizontal speed kept through a
            bounce.
        max_speed_mps: Fastest a ball may leave the racket.
        max_spin_sigmas: A best fit whose spin acceleration lies further
            than this many `spin_accel` sds from its mean abstains: on the
            real recording such fits were flights almost straight at the
            camera, matched by a floater no stroke makes.
        level: The share of the estimate's spread a call must clear the
            line with: 0.95 is the 95% region.
        wide_margin_m: How far beyond that 95% region the deciding line
            must be for an estimated landing to decide a point's winner
            on its own (a confident call). Anything less is at most a
            suggestion. Chosen from hidden seen bounces on the real
            recording (see `landing`).
        call_net: Call "Net" when `level` of the refits fail to clear.
            Off: on hidden seen bounces - all of which had cleared the
            net - about one fit in ten said the ball went into it.
        seed: Seed for the refits, so a re-stage gives the same answer.
        hold_unvalidated_light: Hold estimated landings back for review on
            a recording whose light is unlike the daylight the estimate was
            checked in (`landing.held_light`; owner's decision, 2026-12-10:
            night estimates go to review): a call with room to spare is
            then a suggestion, not a staged winner. The limits are the
            retraining note's (`RetrainingConfig`), so the two cannot
            disagree about what "unlike" means.
    """

    enabled: bool = True
    samples: int = 40
    step_seconds: float = 1 / 60
    max_flight_seconds: float = 2.0
    pixel_sigma: float = 1.5
    contact_pixel_sigma: float = 4.0
    min_observations: int = 8
    min_span_seconds: float = 0.25
    max_rms_px: float = 4.0
    outlier_sigmas: float = 4.0
    iterations: int = 40
    sample_iterations: int = 25
    drag: float = 0.0202
    drag_range: tuple[float, float] = (0.85, 1.2)
    rally_contact_m: tuple[float, float] = (1.0, 0.45)
    serve_contact_m: tuple[float, float] = (2.6, 0.3)
    contact_place_m: float = 1.0
    spin_accel: tuple[float, float] = (-0.5, 2.0)
    restitution: tuple[float, float] = (0.75, 0.07)
    grip: tuple[float, float] = (0.65, 0.12)
    max_speed_mps: float = 70.0
    max_spin_sigmas: float = 2.0
    level: float = 0.95
    wide_margin_m: float = 1.0
    call_net: bool = False
    seed: int = 0
    hold_unvalidated_light: bool = True


@dataclass(frozen=True)
class ScoringConfig:
    """The scoring format the match was played under, as the user states it.

    The defaults are the standard game: advantage scoring, sets to six
    games two clear, a tiebreak to seven at six-all, best of three. Not
    part of what a chunk's output depends on: changing it needs no
    re-tracking, only a re-stage.

    Attributes:
        ad_scoring: Whether games are played with advantage (two clear
            after deuce); False for no-ad, where the point at three-all
            decides the game.
        games_per_set: Games needed to win a set, two clear.
        tiebreak_at: A tiebreak is played when both players have this
            many games; None for an advantage set, played out two clear.
        tiebreak_points: Points needed to win a set's tiebreak, two clear.
        match_tiebreak: Whether the deciding set is replaced by a match
            tiebreak.
        match_tiebreak_points: Points needed to win it, two clear.
        best_of: The most sets the match can have (3 or 5).
        max_unknown: A game with more unseen winners than this is not
            enumerated; nothing is settled in it.
        max_set_games: A set with more games than this is not checked as
            a whole (only game by game).
        suggest_share: An unseen winner the rules do not settle is shown
            as a suggestion when at least this share of its game's legal
            readings give it to the same player. A count of readings,
            not evidence: it is never staged as the winner.
    """

    ad_scoring: bool = True
    games_per_set: int = 6
    tiebreak_at: int | None = 6
    tiebreak_points: int = 7
    match_tiebreak: bool = False
    match_tiebreak_points: int = 10
    best_of: int = 3
    max_unknown: int = 12
    max_set_games: int = 16
    suggest_share: float = 0.75

    def __post_init__(self) -> None:
        """Rejects a format nobody plays.

        Raises:
            ValueError: If a count is below 1, `best_of` is even, or the
                tiebreak would be played before a set could be won.
        """
        counts = (self.games_per_set, self.tiebreak_points, self.match_tiebreak_points)
        if min(counts) < 1 or self.best_of < 1:
            raise ValueError("games, tiebreak points and best_of must all be at least 1.")
        if self.best_of % 2 == 0:
            raise ValueError(f"best_of must be odd, got {self.best_of}.")
        if self.tiebreak_at is not None and self.tiebreak_at < self.games_per_set - 1:
            raise ValueError(
                f"a tiebreak at {self.tiebreak_at}-all would come before a set to "
                f"{self.games_per_set} could be won."
            )


@dataclass(frozen=True)
class RetrainingConfig:
    """When to tell the user a ball model retrained on their footage would help.

    Two separate questions, each answered against a **measured** reference
    (`tracking.conditions.ConditionsReference`, stored at
    `reference_path`; docs/ball-model-training.md records how it was
    measured):

    1. *Does this footage look unlike what the detector was tuned on?* A
       run is outside the reference when its court brightness lies beyond
       the whole reference match's range, or its court colour
       (chromaticity) further from the reference's than any reference
       frame was, by more than the larger of `sigmas` times the
       reference's own spread and a floor. The `sigmas` margin is
       measured; the floors are a judgement - no footage in other
       conditions exists yet to show where the detector starts failing.
    2. *Was the ball tracked worse than on the reference footage?* Rally
       coverage below `relative_coverage` times the reference's measured
       rally coverage. With no measured baseline the absolute
       `weak_coverage` / `weak_confidence` fallbacks apply, and the note
       says they are provisional.

    Attributes:
        reference_path: The conditions reference file; None for none (no
            conditions are then compared, and the note says so).
        sigmas: Margin beyond the reference's range, in its standard
            deviations.
        brightness_floor: The smallest brightness margin, as a fraction of
            the reference's median brightness.
        chroma_floor: The smallest colour margin, in chromaticity units
            (each channel's share of R + G + B).
        relative_coverage: Weak tracking is rally coverage below this
            share of the reference's measured rally coverage.
        relative_confidence: ...or mean ball confidence below this share
            of the reference's.
        weak_coverage: Absolute fallback when the reference has no
            tracking baseline. Mirrors `BallConfig.weak_coverage`.
        weak_confidence: Absolute fallback for mean ball confidence.
        weak_point_share: Weak tracking is also concluded when more than
            this share of the points had weak ball tracking.
        max_abstention: More than this share of shots with no result
            counts as weak event reading.
        min_height_ratio: Footage whose frame height is below this share
            of the reference recording's is flagged as lower resolution
            (`conditions.compare`). 720p against the 1080p reference
            (0.67) is flagged; the bench measured a clear loss at 540p.
        min_fps_ratio: Footage whose nominal frame rate is below this
            share of the reference's is flagged (30 against 60 fps is).
        min_crispness_ratio: Footage whose median frame-to-frame
            crispness (`conditions.crispness`) is below this share of the
            reference's median is flagged as smeared. A judgement between
            measurements (2026-12-10, reference median 1.39): eight 300 s
            stretches of the four real recordings (day and night) had run
            medians 1.16-1.62 (0.83-1.17 of it), the bench's CRF 38 clips
            1.09-1.13 (0.78-0.81), its three-frame blend 0.45 (0.32).
        crispness_bursts: Bursts of consecutive frames crispness is
            measured on, spread evenly over the tracked range at staging
            (so a re-stage measures it too). 0 measures nothing.
        crispness_burst_seconds: Length of each burst.
    """

    reference_path: Path | None = field(
        default_factory=lambda: Path(__file__).resolve().parent
        / "models"
        / "ball_conditions_reference.json"
    )
    sigmas: float = 3.0
    brightness_floor: float = 0.25
    chroma_floor: float = 0.03
    relative_coverage: float = 0.6
    relative_confidence: float = 0.6
    weak_coverage: float = 0.5
    weak_confidence: float = 0.25
    weak_point_share: float = 0.5
    max_abstention: float = 0.6
    min_height_ratio: float = 0.75
    min_fps_ratio: float = 0.75
    min_crispness_ratio: float = 0.6
    crispness_bursts: int = 16
    crispness_burst_seconds: float = 1.0


@dataclass(frozen=True)
class DeadTimeConfig:
    """The dead-time pre-pass: skipping stretches with no ball-strike sounds.

    Off by default. Measured on the one real recording (docs/ball-model-
    training.md): these settings skip 15.6% of the 95-minute match and
    none of the 683 shots SwingVision recorded falls in a skipped stretch -
    but with 4s of padding instead of 5, one does, and the settings were
    chosen on that same recording. Treat the margin as thin.

    Attributes:
        enabled: Run the pre-pass and skip what it finds.
        min_strength: Weakest strike, in units of the recording's
            `percentile` onset.
        percentile: The onset percentile strengths are scaled by.
        separation_seconds: Two peaks closer than this are one strike.
        join_seconds: Strikes this close belong to one burst of play.
        min_strikes: A burst needs this many strikes to count as play.
        pad_before: Tracked before a burst's first strike, seconds (a
            serve's toss and bounce come before its strike).
        pad_after: Tracked after its last strike (a ball still in flight,
            bouncing out).
        min_dead_seconds: Only quiet stretches at least this long are
            skipped; shorter ones are tracked.
    """

    enabled: bool = False
    min_strength: float = 1.0
    percentile: float = 99.0
    separation_seconds: float = 0.08
    join_seconds: float = 6.0
    min_strikes: int = 2
    pad_before: float = 5.0
    pad_after: float = 5.0
    min_dead_seconds: float = 10.0


@dataclass(frozen=True)
class PipelineConfig:
    """How a whole recording is walked: chunks, overlap, checkpoints.

    The tracker costs about 80ms a 1080p frame on the development CPU -
    some 7.5 hours for a 95-minute match - and the machine is short on
    memory. So the video is processed in bounded chunks, each written to
    disk as it finishes, and a run that is killed resumes from the first
    unfinished chunk.

    Attributes:
        chunk_seconds: Length of the stretch each chunk owns.
        overlap_seconds: Extra video read on each side of a chunk, so the
            ball linker, the event rules and the motion detector's clutter
            map have context at the chunk's edges. Events are only kept
            from the stretch a chunk owns (see `stitch_margin_seconds`).
            Must exceed `stitch_margin_seconds` and should exceed the
            longest gap between hits in a point (4.9s measured).
        stitch_margin_seconds: Each chunk also keeps the events it found
            this close beyond either edge of its own stretch. Where two
            chunks saw the same event near their shared edge, one copy is
            kept; this is what stops a hit timed 149.99s by one chunk and
            150.01s by the next being kept twice or dropped.
        stitch_tolerance_seconds: Two events of the same kind (and side)
            from neighbouring chunks closer than this are the same event.
            Below `EventConfig.min_flight_seconds` (0.3s), so two real
            hits are never merged.
        work_dir: Where checkpoints are kept; `<pending_dir>/tracking_work`
            when None.
        keep_checkpoints: Keep the chunk files after the match is staged,
            so a re-stage after changing segmentation settings costs no
            tracking. They are small (a few MB per chunk).
        check_drift: Re-calibrate at the start of every chunk and note
            any chunk where the court has moved in the picture.
        drift_warn_px: Movement, in pixels, above which that note is made.
        drift_probe_seconds: At staging, the court is also looked for
            inside every chunk this often and at its end (`tracking.drift`),
            so a camera that moves mid-chunk - or in a run shorter than
            one chunk - is noticed. Warn-only: it changes no tracked value
            and is not part of the settings fingerprint, so a re-stage of
            older checkpoints is checked too. None turns it off.
        drift_probe_span_seconds: Seconds of video one look's frames are
            spread over.
        drift_probe_frames: Frames per look, blended by median.
        drift_screen_px: A look whose calibration in use lies further than
            this (mean px, `calibrate.line_alignment_px`) from the painted
            lines is calibrated afresh to measure how far the court moved;
            nearer, it is taken as steady without that cost. Measured on
            the reference recording (2026-12-10): a calibration on its own
            frames reads 0.1-0.4 px; moved 6 px diagonally 1.9 px, but
            moved 6 px sideways only 0.9 px and 10 px sideways 1.5 px
            (few painted lines run across a sideways shift). At 1.0 a
            sideways slide under about 7 px can pass unmeasured.
        drift_rise_px: Past the screen, a look must also read this much
            worse than the same calibration on the chunk's opening frames
            before the court is calibrated afresh - so a recording whose
            lines always read high (2026-08-18 part 1: 2.5-3.5 px) is not
            taken for one that moved.
        recalibrate: Adopt a chunk's re-calibration when the court has
            moved and the new calibration lies closer to the painted lines
            (see `pipeline.TrackerPipeline._chunk_calibration`).
        recalibrate_px: Movement from the calibration in use, in pixels,
            above which a re-calibration is considered. Above the measured
            noise: two re-calibrations 20s apart on the real recording
            differed by 0.7-3.4px (median 1.9px, 9 pairs), while the camera
            itself crept 5-6.5px over the match.
        max_recalibrate_jump: Movement from the calibration in use, as a
            fraction of the image diagonal, above which a re-calibration is
            not taken for the camera creeping but for a different court
            placement, and is refused however well it lines up - line
            alignment is measured only on the part of a court inside the
            frame, so a small, wrong court in a corner can score as well
            as the right one. 0.05 is 110 px at 1080p: creep measured on
            the real recordings was 5-12 px between chunks, and the wrong
            jumps on 2026-08-18 part 2 were 567-1553 px. A refused jump is
            named in an UNDETERMINED note. None never refuses on distance.
        alignment_frames: Frames, from the middle of the chunk, the two
            calibrations are compared on (blended by median).
        decode_hole_frames: A run of at least this many frames that the
            timestamp index lists but decoding never produced is reported
            as a hole in the footage.
        calibrate_at: Where in the run the court is calibrated from,
            seconds after its start.
        calibrate_retry_seconds: When the court calibration abstains at
            `calibrate_at` (or is not yet confirmed, see
            `calibration_confirmations`), it is tried again this many
            seconds later, in order, before the run gives up - a player
            or a passer-by in front of a line, or a camera still being
            settled, at the very start is common (on the 2026-12-01 recording it abstained at
            0s and succeeded from 10s). A moment whose sampled stretch
            (`CalibrationConfig.median_span_seconds`) would run past the
            run's end is not tried. Empty means no retries. Not part of
            the settings fingerprint; the moment used is the run's
            `calibration_source` ("auto@<seconds>").
        calibration_confirmations: How many of those moments must find the
            same court placement (within `max_recalibrate_jump`) before
            the run's calibration is trusted; the earliest is used. A
            chance fit to fences, trees or another court is rarely found
            twice in the same place; the court being played on is. When the
            moments run out first, the placement found most often is used
            with an UNDETERMINED note. 1 trusts the first calibration, as
            before. Not part of the settings fingerprint (the moment used
            is the run's `calibration_source`).
        discard_pad_seconds: A discarded kink this close to a point is
            listed with it in the staged match (`pipeline.discards_block`).
        max_staged_discards: Most discarded kinks listed there.
        save_candidates: Write each tracked chunk's ball candidates (and
            the other inputs of linking and the event rules) to a sidecar
            next to its checkpoint, so `tracking.replay` can re-run
            linking and events without the video. Not part of the
            settings fingerprint.
        record_timing: Write each tracked chunk's per-stage wall and CPU
            time to `chunk_NNNN_timing.json` and the run's totals to
            `timing_summary.json` (`tracking.timing`). Not part of the
            settings fingerprint.
    """

    chunk_seconds: float = 150.0
    overlap_seconds: float = 8.0
    stitch_margin_seconds: float = 1.0
    stitch_tolerance_seconds: float = 0.2
    work_dir: Path | None = None
    keep_checkpoints: bool = True
    check_drift: bool = True
    drift_warn_px: float = 6.0
    drift_probe_seconds: float | None = 75.0
    drift_probe_span_seconds: float = 3.0
    drift_probe_frames: int = 3
    drift_screen_px: float = 1.0
    drift_rise_px: float = 0.5
    recalibrate: bool = True
    recalibrate_px: float = 4.0
    max_recalibrate_jump: float | None = 0.05
    alignment_frames: int = 5
    decode_hole_frames: int = 3
    calibrate_at: float = 0.0
    calibrate_retry_seconds: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0)
    calibration_confirmations: int = 2
    discard_pad_seconds: float = 1.0
    max_staged_discards: int = 500
    save_candidates: bool = True
    record_timing: bool = True


@dataclass(frozen=True)
class TrackerConfig:
    """Everything the tracker is configured by, one field per stage.

    Attributes:
        video: Decode and timestamp-index settings.
        court: Court-line detection settings.
        calibration: Homography fit and validation settings.
        models: Learned-model choice and weight storage.
        players: Person detection, tracking and identity settings.
        ball: Ball candidate detection and track linking settings.
        heatmap: How the learned ball model is run, when it is used.
        events: Hit, bounce, net and shot-result settings.
        strokes: Stroke classification settings.
        stroke_model: Which stroke classifier is used (rules, learned,
            hybrid) and how the learned one is trained.
        segment: Serve-attempt and point segmentation settings.
        assemble: `RawShotRow` emission settings.
        scoring: The scoring format the match was played under.
        landing: Estimating unseen landings from the ball's flight.
        ends: Change-of-ends review settings.
        pipeline: Chunking, overlap and checkpoint settings.
        retraining: When the "retraining recommended" note is given.
        dead_time: The dead-time pre-pass.
    """

    video: VideoConfig = field(default_factory=VideoConfig)
    court: CourtConfig = field(default_factory=CourtConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    players: PlayerConfig = field(default_factory=PlayerConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    heatmap: HeatmapConfig = field(default_factory=HeatmapConfig)
    events: EventConfig = field(default_factory=EventConfig)
    strokes: StrokeConfig = field(default_factory=StrokeConfig)
    stroke_model: StrokeModelConfig = field(default_factory=StrokeModelConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    assemble: AssembleConfig = field(default_factory=AssembleConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    landing: LandingConfig = field(default_factory=LandingConfig)
    ends: EndsConfig = field(default_factory=EndsConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    retraining: RetrainingConfig = field(default_factory=RetrainingConfig)
    dead_time: DeadTimeConfig = field(default_factory=DeadTimeConfig)
